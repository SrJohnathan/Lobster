//! Forward híbrido do Qwen4 pelo plano residente no Vulkan (F2/F3).
//!
//! As camadas delta net rodam inteiras no plano: `mix`/`combine` das
//! hyper-connections, projeções Q8_0 (`qkv`/`z`, `beta`/`alpha` e `ssm_out`),
//! conv causal, L2 norm, portões, recorrência com estado persistente e norma
//! com gate. As camadas QSA também rodam no plano (F3): projeções, RMSNorm por
//! cabeça, IMRoPE por seções, KV q4_0 e indexador residentes, atenção sobre as
//! células selecionadas, gate e saída — em uma submissão por camada quando
//! todos os blocos completos do indexador cabem no `top_k` (seleção identidade
//! sobre o prefixo) e em duas acima disso, quando a seleção dos blocos
//! acontece no host com as pontuações lidas do dispositivo. Da MoE (F4), o roteador (produto denso exato) e o
//! especialista compartilhado (Q8_0 + SwiGLU) rodam no plano; os especialistas
//! roteados continuam no CPU e a cabeça final roda no plano. O bloco MTP tem
//! o próprio passo no plano (`mtp_plan`), com o mesmo corte.

pub(crate) mod batch_plan;
pub(crate) mod delta_plan;
pub(crate) mod hc_plan;
pub(crate) mod mtp_commit;
pub(crate) mod mtp_plan;
pub(crate) mod qsa_commit;
pub(crate) mod qsa_layer;
pub(crate) mod qsa_plan;
mod state;

use lobster_core_backend::{Backend, DevicePlan, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::error::ModelError;

use crate::moe::MoeLayer;

use super::blocks::AttentionWeights;
use super::cache::Qwen4Cache;
use super::delta_net::DeltaNetLayer;
use super::hc;
use super::model::Qwen4Model;
use super::profile::{Section, Timer};
use super::workspace::Qwen4Workspace;

pub(crate) use batch_plan::step_batch_plan;
#[cfg(test)]
pub(crate) use state::pull_delta_state;
pub(crate) use state::pull_device_state;
pub(crate) use state::pull_mtp_state;

/// Indica se o plano do Qwen4 está ligado (`LOBSTER_QWEN4_PLAN=0` desliga).
///
/// Serve para A/B entre a F2 (plano) e o caminho F1 no mesmo binário.
fn plan_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LOBSTER_QWEN4_PLAN")
            .map(|value| value != "0")
            .unwrap_or(true)
    })
}

/// Aloca um tensor F32 residente com as dimensões informadas.
pub(super) fn alloc(
    plan: &mut dyn DevicePlan,
    dims: &[usize],
) -> Result<DeviceTensorId, ModelError> {
    Ok(plan.alloc(Shape::new(dims.to_vec()), DType::F32)?)
}

/// Envia um vetor F32 do host para um tensor residente com a forma dada.
pub(super) fn upload_f32(
    plan: &mut dyn DevicePlan,
    tensor: DeviceTensorId,
    dims: &[usize],
    values: &[f32],
) -> Result<(), ModelError> {
    let host = Tensor::from_f32(Shape::new(dims.to_vec()), values.to_vec())?;
    plan.upload(tensor, &host)?;
    Ok(())
}

/// Lê um tensor residente marcado para leitura no vetor `out`.
pub(super) fn download_f32(
    plan: &mut dyn DevicePlan,
    tensor: DeviceTensorId,
    dims: &[usize],
    out: &mut [f32],
) -> Result<(), ModelError> {
    let mut buffer = Tensor::zeros_f32(Shape::new(dims.to_vec()))?;
    plan.read_output(tensor, &mut buffer)?;
    let data = buffer
        .as_f32()
        .ok_or(ModelError::InvalidConfig("leitura do plano deve ser F32"))?;
    out.copy_from_slice(data);
    Ok(())
}

/// Registra no plano o especialista compartilhado da MoE (gate/up, SwiGLU e
/// down) sobre `mixed` e devolve o tensor de saída a ler de volta.
///
/// O host soma a saída ao bloco com [`MoeLayer::accumulate_shared`], o que
/// mantém a mesma ordem do caminho CPU (idêntico bit a bit com o shader
/// `swiglu` e o kernel Q8_0 exatos).
pub(super) fn shared_expert_plan(
    plan: &mut dyn DevicePlan,
    ffn: &MoeLayer,
    mixed: DeviceTensorId,
) -> Result<DeviceTensorId, ModelError> {
    let shared = ffn.shared().ok_or(ModelError::InvalidConfig(
        "MoE sem especialista compartilhado",
    ))?;
    let ff = ffn
        .shared_ff()
        .ok_or(ModelError::InvalidConfig("MoE sem largura compartilhada"))?;
    let gate = alloc(plan, &[ff])?;
    let up = alloc(plan, &[ff])?;
    let act = alloc(plan, &[ff])?;
    let down = alloc(plan, &[ffn.n_embd()])?;
    plan.mat_vec(&shared.gate, mixed, gate)?;
    plan.mat_vec(&shared.up, mixed, up)?;
    plan.swiglu(gate, up, act)?;
    plan.mat_vec(&shared.down, act, down)?;
    Ok(down)
}

/// Executa um token pelo tronco e pela cabeça usando o plano Vulkan.
///
/// Retorna `Ok(false)` quando o plano está desligado ou o backend não o
/// oferece; nesse caso cache e workspace não foram alterados e o chamador
/// segue pelo caminho F1/CPU. No sucesso, `workspace.hidden` e
/// `workspace.residual` ficam com os valores finais do token e o estado delta
/// net passa a existir só no dispositivo (host marcado como inválido).
pub(super) fn step_plan(
    model: &Qwen4Model,
    cpu: &dyn Backend,
    gpu: &dyn Backend,
    token: u32,
    cache: &mut Qwen4Cache,
    workspace: &mut Qwen4Workspace,
) -> Result<bool, ModelError> {
    if !plan_enabled() {
        return Ok(false);
    }
    if gpu.begin_device_plan()?.is_none() {
        return Ok(false);
    }
    // Sem KV q4_0 no host (ex.: cache F32) as camadas QSA não têm estado do
    // dispositivo; o token inteiro segue pelo caminho F1 no CPU.
    if !qsa_layer::plan_supported(model, cache)? {
        return Ok(false);
    }
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let n_layers = config.n_layers;
    {
        let _embed = Timer::start(Section::Embed);
        cpu.embedding(
            &model.weights.token_embd,
            token as usize,
            &mut workspace.embedding,
        )?;
        let embedding = workspace
            .embedding
            .as_f32()
            .ok_or(ModelError::InvalidConfig("embedding deve ser F32"))?;
        workspace.residual.clear();
        for _ in 0..hc_count {
            workspace.residual.extend_from_slice(embedding);
        }
    }
    // Combine do MoE adiado para o plano seguinte (`block` e `inject` no host).
    let mut pending: Option<(Vec<f32>, Vec<f32>)> = None;
    for index in 0..n_layers {
        if config.is_ple(index) {
            if let Some((block_moe, inject)) = pending.take() {
                hc::combine(&mut workspace.residual, &block_moe, &inject, n_embd)?;
            }
            let _ple = Timer::start(Section::Ple);
            let ple = model
                .weights
                .ple
                .as_ref()
                .ok_or(ModelError::InvalidConfig("camada PLE ausente"))?;
            workspace.residual = ple.forward_token(cpu, &workspace.residual, token, cache)?;
        }
        let block = &model.weights.blocks[index];
        match &block.attn {
            AttentionWeights::Qsa(layer) => {
                // A camada seguinte só precisa do residual final no host se
                // rodar no CPU (QSA) ou trocar o residual (PLE).
                let next_needs_host = index + 1 < n_layers
                    && (!config.is_recurrent(index + 1) || config.is_ple(index + 1));
                qsa_layer::run(
                    model,
                    cpu,
                    gpu,
                    index,
                    layer,
                    cache,
                    workspace,
                    &mut pending,
                    next_needs_host,
                )?;
            }
            AttentionWeights::Delta(layer) => {
                // A camada seguinte só precisa do residual final no host se
                // rodar no CPU (QSA) ou trocar o residual (PLE).
                let next_needs_host = index + 1 < n_layers
                    && (!config.is_recurrent(index + 1) || config.is_ple(index + 1));
                run_delta_layer(
                    model,
                    cpu,
                    gpu,
                    index,
                    layer,
                    cache,
                    workspace,
                    &mut pending,
                    next_needs_host,
                )?;
            }
        }
    }
    {
        let _head = Timer::start(Section::Head);
        run_head_plan(model, gpu, workspace, &mut pending)?;
    }
    Ok(true)
}

/// Executa uma camada delta net: `mix`, atenção, combine, `mix` da FFN e MoE.
///
/// O plano cobre tudo menos a MoE: o combine do bloco da MoE fica adiado em
/// `pending` (e roda no plano seguinte) ou é aplicado aqui mesmo, quando a
/// camada seguinte precisa do residual no host.
#[allow(clippy::too_many_arguments)]
fn run_delta_layer(
    model: &Qwen4Model,
    cpu: &dyn Backend,
    gpu: &dyn Backend,
    index: usize,
    layer: &DeltaNetLayer,
    cache: &mut Qwen4Cache,
    workspace: &mut Qwen4Workspace,
    pending: &mut Option<(Vec<f32>, Vec<f32>)>,
    next_needs_host: bool,
) -> Result<(), ModelError> {
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let block = &model.weights.blocks[index];
    let _attn = Timer::start(Section::Attn);
    let Some(mut plan) = gpu.begin_device_plan()? else {
        return Err(ModelError::InvalidConfig(
            "plano Vulkan indisponível no meio do token",
        ));
    };
    let residual = alloc(&mut *plan, &[hc_count, n_embd])?;
    upload_f32(
        &mut *plan,
        residual,
        &[hc_count, n_embd],
        &workspace.residual,
    )?;
    if let Some((block_moe, inject)) = pending.take() {
        let block_id = alloc(&mut *plan, &[n_embd])?;
        upload_f32(&mut *plan, block_id, &[n_embd], &block_moe)?;
        let inject_id = alloc(&mut *plan, &[hc_count])?;
        upload_f32(&mut *plan, inject_id, &[hc_count], &inject)?;
        plan.hc_combine(residual, block_id, inject_id, n_embd)?;
    }
    let mix = hc_plan::mix(&mut *plan, &block.attn_mix, residual)?;
    let inject = mix
        .inject
        .ok_or(ModelError::InvalidConfig("mixer HC de atenção sem injeção"))?;
    // Enquanto o host é a cópia válida da camada, o estado é enviado; depois
    // do primeiro passo no plano o dispositivo manda e o buffer é reaproveitado.
    let upload_state = !cache.delta_layer_on_device(index);
    let cache_id = cache.device_id();
    let (history, state) = {
        let delta = cache.delta_mut(index)?;
        plan.attach_delta_state(
            cache_id,
            index,
            delta.history(),
            delta.state(),
            upload_state,
        )?
    };
    let attn_out = delta_plan::attention(&mut *plan, layer, mix.mixed, history, state)?;
    plan.hc_combine(residual, attn_out, inject, n_embd)?;
    let ffn_mix = hc_plan::mix(&mut *plan, &block.ffn_mix, residual)?;
    let inject_ffn = ffn_mix
        .inject
        .ok_or(ModelError::InvalidConfig("mixer HC de FFN sem injeção"))?;
    let n_expert = block.ffn.n_expert();
    let router_logits = alloc(&mut *plan, &[n_expert])?;
    plan.mat_vec_dense_exact(block.ffn.router(), ffn_mix.mixed, router_logits)?;
    let shared_down = shared_expert_plan(&mut *plan, &block.ffn, ffn_mix.mixed)?;
    plan.request_readback(residual)?;
    plan.request_readback(ffn_mix.mixed)?;
    plan.request_readback(inject_ffn)?;
    plan.request_readback(router_logits)?;
    plan.request_readback(shared_down)?;
    plan.commit()?;
    let mut residual_host = vec![0.0f32; hc_count * n_embd];
    download_f32(
        &mut *plan,
        residual,
        &[hc_count, n_embd],
        &mut residual_host,
    )?;
    let mut mixed_host = vec![0.0f32; n_embd];
    download_f32(&mut *plan, ffn_mix.mixed, &[n_embd], &mut mixed_host)?;
    let mut inject_host = vec![0.0f32; hc_count];
    download_f32(&mut *plan, inject_ffn, &[hc_count], &mut inject_host)?;
    let mut router_host = vec![0.0f32; n_expert];
    download_f32(&mut *plan, router_logits, &[n_expert], &mut router_host)?;
    let mut shared_host = vec![0.0f32; n_embd];
    download_f32(&mut *plan, shared_down, &[n_embd], &mut shared_host)?;
    drop(plan);
    drop(_attn);
    cache.mark_delta_layer_on_device(index);
    workspace.residual.copy_from_slice(&residual_host);
    let _moe = Timer::start(Section::Moe);
    {
        let _router = Timer::start(Section::MoeRouter);
        block
            .ffn
            .select_from_logits(&router_host, &mut workspace.moe[index]);
    }
    block.ffn.forward_routed(
        cpu,
        &mixed_host,
        &mut workspace.block,
        &mut workspace.moe[index],
    )?;
    let scale = block
        .ffn
        .shared_gate_scale(&mixed_host)
        .ok_or(ModelError::InvalidConfig(
            "MoE sem especialista compartilhado",
        ))?;
    {
        let _shared = Timer::start(Section::MoeShared);
        block
            .ffn
            .accumulate_shared(&mut workspace.block, &shared_host, scale);
    }
    drop(_moe);
    if next_needs_host {
        hc::combine(
            &mut workspace.residual,
            &workspace.block,
            &inject_host,
            n_embd,
        )?;
    } else {
        *pending = Some((workspace.block.clone(), inject_host));
    }
    Ok(())
}

/// Executa a cabeça HC final no plano, aplicando antes o combine adiado.
fn run_head_plan(
    model: &Qwen4Model,
    gpu: &dyn Backend,
    workspace: &mut Qwen4Workspace,
    pending: &mut Option<(Vec<f32>, Vec<f32>)>,
) -> Result<(), ModelError> {
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let Some(mut plan) = gpu.begin_device_plan()? else {
        return Err(ModelError::InvalidConfig(
            "plano Vulkan indisponível na cabeça",
        ));
    };
    let residual = alloc(&mut *plan, &[hc_count, n_embd])?;
    upload_f32(
        &mut *plan,
        residual,
        &[hc_count, n_embd],
        &workspace.residual,
    )?;
    if let Some((block_moe, inject)) = pending.take() {
        let block_id = alloc(&mut *plan, &[n_embd])?;
        upload_f32(&mut *plan, block_id, &[n_embd], &block_moe)?;
        let inject_id = alloc(&mut *plan, &[hc_count])?;
        upload_f32(&mut *plan, inject_id, &[hc_count], &inject)?;
        plan.hc_combine(residual, block_id, inject_id, n_embd)?;
    }
    let head = hc_plan::mix(&mut *plan, &model.weights.head, residual)?;
    if head.inject.is_some() {
        return Err(ModelError::InvalidConfig(
            "cabeça HC não deve produzir injeção",
        ));
    }
    plan.request_readback(head.mixed)?;
    plan.request_readback(residual)?;
    plan.commit()?;
    download_f32(&mut *plan, head.mixed, &[n_embd], &mut workspace.hidden)?;
    download_f32(
        &mut *plan,
        residual,
        &[hc_count, n_embd],
        &mut workspace.residual,
    )?;
    Ok(())
}
