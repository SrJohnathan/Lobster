//! Perfil opcional do backend Vulkan via `LOBSTER_VULKAN_PROFILE=1`.
//!
//! O perfil é apenas informativo: imprime no stderr o tempo de cada fase de um
//! commit de plano (preparo, descritores, gravação, submissão e espera), o
//! tempo de submissão e de espera do fence em cada despacho síncrono e, por
//! despacho de plano, o tempo de GPU medido com timestamps do Vulkan, agregado
//! por tipo de shader. Nada é medido quando a variável não está ativa.

use std::sync::OnceLock;
use std::time::Instant;

use ash::vk;

use crate::device::Context;
use crate::shader::ShaderKind;

/// Indica se o perfil detalhado está ativo (lido uma única vez do ambiente).
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LOBSTER_VULKAN_PROFILE")
            .map(|value| value != "0" && !value.is_empty())
            .unwrap_or(false)
    })
}

/// Tempo em microssegundos entre `start` e `end`.
pub(crate) fn micros(start: Instant, end: Instant) -> f64 {
    end.duration_since(start).as_secs_f64() * 1.0e6
}

/// Emite uma linha de perfil no stderr quando o perfil está ativo.
pub(crate) fn line(args: std::fmt::Arguments<'_>) {
    if enabled() {
        eprintln!("vulkan profile: {args}");
    }
}

/// Índice da consulta de timestamp de início ou fim de um despacho.
pub(crate) fn timestamp_index(dispatch_index: usize, end: bool) -> u32 {
    dispatch_index as u32 * 2 + u32::from(end)
}

/// Quantidade de consultas de timestamp usadas por um commit.
pub(crate) fn timestamp_queries(dispatches: u32) -> u32 {
    dispatches * 2
}

/// Limpa o pool de timestamps antes de gravar um novo commit.
pub(crate) fn reset_timestamps(context: &Context, queries: u32) {
    // SAFETY: o command buffer do plano está em gravação e o pool tem
    // `PLAN_MAX_DISPATCHES * 2` consultas; `queries` não excede esse total.
    unsafe {
        context.device.cmd_reset_query_pool(
            context.plan_command_buffer,
            context.plan_query_pool,
            0,
            queries,
        );
    }
}

/// Grava um timestamp no estágio de computação do command buffer do plano.
pub(crate) fn write_timestamp(context: &Context, query: u32) {
    // SAFETY: `query` está dentro do pool de timestamps e o command buffer do
    // plano está em gravação; o perfil só é ativado com timestamps suportados.
    unsafe {
        context.device.cmd_write_timestamp(
            context.plan_command_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            context.plan_query_pool,
            query,
        );
    }
}

/// Lê os timestamps do commit e imprime o tempo de GPU por tipo de shader.
///
/// `kinds` contém o índice de `ShaderKind` de cada despacho na ordem gravada.
/// A diferença entre o fim de um despacho e o início do seguinte é reportada
/// como `gap` (barreiras e trocas de pipeline entre despachos).
pub(crate) fn finish_gpu_profile(context: &Context, kinds: &[usize], dispatches: u32) {
    let queries = timestamp_queries(dispatches);
    let mut results = vec![0u64; queries as usize];
    // SAFETY: o fence do plano já foi aguardado, então todas as consultas
    // gravadas estão disponíveis e o pool tem `queries` consultas.
    let status = unsafe {
        context.device.get_query_pool_results(
            context.plan_query_pool,
            0,
            &mut results,
            vk::QueryResultFlags::TYPE_64,
        )
    };
    if status.is_err() {
        line(format_args!("timestamps do plano indisponíveis"));
        return;
    }
    let period = f64::from(context.timestamp_period);
    let bits = context.timestamp_valid_bits.min(64);
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let to_us = |ticks: u64| (ticks & mask) as f64 * period / 1000.0;
    if std::env::var_os("LOBSTER_VULKAN_DISPATCH").is_some() {
        let mut line = String::new();
        for (index, &kind) in kinds.iter().enumerate() {
            let begin = results[index * 2] & mask;
            let end = results[index * 2 + 1] & mask;
            let delta = to_us(end.wrapping_sub(begin));
            let label = ShaderKind::ALL.get(kind).map(|k| k.label()).unwrap_or("?");
            line.push_str(&format!(" {index}:{label}={delta:.1}"));
        }
        eprintln!("dispatch detail:{line}");
    }
    let mut per_kind = [0.0f64; ShaderKind::COUNT];
    let mut counts = [0u32; ShaderKind::COUNT];
    let mut total_us = 0.0f64;
    let mut gap_us = 0.0f64;
    for (index, &kind) in kinds.iter().enumerate() {
        let begin = results[index * 2] & mask;
        let end = results[index * 2 + 1] & mask;
        let delta_us = to_us(end.wrapping_sub(begin));
        if kind < ShaderKind::COUNT {
            per_kind[kind] += delta_us;
            counts[kind] += 1;
        }
        total_us += delta_us;
        if index > 0 {
            let prev_end = results[index * 2 - 1] & mask;
            gap_us += to_us(begin.wrapping_sub(prev_end));
        }
    }
    let mut detail = String::new();
    for kind in ShaderKind::ALL {
        let index = kind.index();
        if counts[index] == 0 {
            continue;
        }
        let avg = per_kind[index] / f64::from(counts[index]);
        detail.push_str(&format!(" {}:{}x{:.1}us", kind.label(), counts[index], avg));
    }
    line(format_args!(
        "gpu dispatches={} total={:.1}us gap={:.1}us |{}",
        dispatches, total_us, gap_us, detail
    ));
}
