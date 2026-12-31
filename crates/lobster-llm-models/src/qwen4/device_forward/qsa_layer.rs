//! Camada QSA completa no plano Vulkan (F3): `mix` das hyper-connections,
//! metade de estado/pontuação (`qsa_plan::prepare`), seleção das células no
//! host, atenção/gate/saída (`qsa_plan::attend`), `combine` e `mix` da FFN.
//!
//! São duas submissões por camada: a primeira termina com as pontuações dos
//! blocos do indexador lidas pelo host; a segunda reusa os buffers
//! persistentes da camada e atende as células escolhidas. Da MoE, o roteador e
//! o especialista compartilhado rodam no plano (F4) e só os especialistas
//! roteados ficam no CPU; o combine dela fica adiado em `pending` (ou é
//! aplicado no host, quando a camada seguinte precisa do residual).

use lobster_core_backend::{Backend, DevicePlan, DeviceTensorId};

use crate::error::ModelError;

use super::super::blocks::AttentionWeights;
use super::super::cache::Qwen4Cache;
use super::super::hc;
use super::super::model::Qwen4Model;
use super::super::profile::{Section, Timer};
use super::super::qsa::QsaLayer;
use super::super::workspace::Qwen4Workspace;
use super::{alloc, download_f32, hc_plan, qsa_plan, shared_expert_plan, upload_f32};

/// Verifica se as camadas QSA do modelo podem rodar pelo plano: o cache do
/// host precisa guardar K/V em q4_0 (o formato dos buffers residentes).
pub(super) fn plan_supported(
    model: &Qwen4Model,
    cache: &mut Qwen4Cache,
) -> Result<bool, ModelError> {
    for (index, block) in model.weights.blocks.iter().enumerate() {
        if matches!(block.attn, AttentionWeights::Qsa(_))
            && !cache.qsa_mut(index)?.supports_device_q4_0()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

// Sobe o residual e o combine adiado para um plano novo.
fn upload_residual(
    plan: &mut dyn DevicePlan,
    n_embd: usize,
    hc_count: usize,
    residual_host: &[f32],
) -> Result<DeviceTensorId, ModelError> {
    let residual = alloc(plan, &[hc_count, n_embd])?;
    upload_f32(plan, residual, &[hc_count, n_embd], residual_host)?;
    Ok(residual)
}

/// Executa uma camada QSA inteira no plano e a MoE no CPU.
///
/// O combine adiado em `pending` é aplicado aqui, no host, antes de subir o
/// residual. No sucesso, `workspace.residual` fica com o residual após o
/// combine da atenção e o estado QSA da camada passa a existir só no
/// dispositivo.
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    model: &Qwen4Model,
    cpu: &dyn Backend,
    gpu: &dyn Backend,
    index: usize,
    layer: &QsaLayer,
    cache: &mut Qwen4Cache,
    workspace: &mut Qwen4Workspace,
    pending: &mut Option<(Vec<f32>, Vec<f32>)>,
    next_needs_host: bool,
) -> Result<(), ModelError> {
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let n_heads = layer.n_heads;
    let head_dim = layer.head_dim;
    let position = cache.position();
    let capacity = cache.capacity();
    let expected = (
        layer.n_kv_heads,
        head_dim,
        layer.indexer.dim(),
        layer.indexer.kpool(),
    );
    if cache.dimensions() != expected {
        return Err(ModelError::CacheMismatch);
    }
    if position >= capacity {
        return Err(ModelError::ContextLengthExceeded { capacity });
    }
    if let Some((block_moe, inject)) = pending.take() {
        hc::combine(&mut workspace.residual, &block_moe, &inject, n_embd)?;
    }
    let block = &model.weights.blocks[index];
    let cache_id = cache.device_id();
    let upload_state = !cache.qsa_layer_on_device(index);

    // Primeira submissão: estado do token (KV q4_0, chaves do indexador) e
    // pontuação dos blocos, com a query e o gate lidos de volta.
    let attn_timer = Timer::start(Section::Attn);
    let mut plan = gpu.begin_device_plan()?.ok_or(ModelError::InvalidConfig(
        "plano Vulkan indisponível na camada QSA",
    ))?;
    let residual = upload_residual(&mut *plan, n_embd, hc_count, &workspace.residual)?;
    let mix = hc_plan::mix(&mut *plan, &block.attn_mix, residual)?;
    let inject = mix
        .inject
        .ok_or(ModelError::InvalidConfig("mixer HC de atenção sem injeção"))?;
    let (keys, values, raw, pooled) = {
        let layer_cache = cache.qsa_mut(index)?;
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (raw_values, pooled_values) = if upload_state {
            (layer_cache.raw_values(), layer_cache.pooled_values())
        } else {
            (Vec::new(), Vec::new())
        };
        plan.attach_qsa_state(
            cache_id,
            index,
            keys_t,
            values_t,
            &raw_values,
            &pooled_values,
            layer_cache.indexer_dim(),
            layer_cache.kpool(),
            if upload_state { position } else { 0 },
            upload_state,
        )?
    };
    let prepared = qsa_plan::prepare(
        &mut *plan, layer, mix.mixed, keys, values, raw, pooled, position, capacity,
    )?;
    plan.request_readback(prepared.query)?;
    plan.request_readback(prepared.gate)?;
    plan.request_readback(inject)?;
    if let Some(scores) = prepared.scores {
        plan.request_readback(scores)?;
    }
    plan.commit()?;
    let head_values = n_heads * head_dim;
    let mut query_host = vec![0.0f32; head_values];
    download_f32(
        &mut *plan,
        prepared.query,
        &[n_heads, head_dim],
        &mut query_host,
    )?;
    let mut gate_host = vec![0.0f32; head_values];
    download_f32(
        &mut *plan,
        prepared.gate,
        &[n_heads, head_dim],
        &mut gate_host,
    )?;
    let mut inject_host = vec![0.0f32; hc_count];
    download_f32(&mut *plan, inject, &[hc_count], &mut inject_host)?;
    let kpool = layer.indexer.kpool();
    let scores_host = match prepared.scores {
        Some(scores) => {
            let blocks = (position + 1) / kpool;
            let mut values = vec![0.0f32; blocks];
            download_f32(&mut *plan, scores, &[blocks], &mut values)?;
            values
        }
        None => Vec::new(),
    };
    drop(plan);
    let cells = qsa_plan::select_cells(&scores_host, layer.indexer.top_blocks(), kpool, position);

    // Segunda submissão: atenção nas células escolhidas, gate, saída,
    // combine da atenção e mix da FFN.
    let mut plan = gpu.begin_device_plan()?.ok_or(ModelError::InvalidConfig(
        "plano Vulkan indisponível na camada QSA",
    ))?;
    let residual = upload_residual(&mut *plan, n_embd, hc_count, &workspace.residual)?;
    let inject_id = alloc(&mut *plan, &[hc_count])?;
    upload_f32(&mut *plan, inject_id, &[hc_count], &inject_host)?;
    let (keys, values) = {
        let layer_cache = cache.qsa_mut(index)?;
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (keys_id, values_id, _, _) = plan.attach_qsa_state(
            cache_id,
            index,
            keys_t,
            values_t,
            &[],
            &[],
            layer_cache.indexer_dim(),
            layer_cache.kpool(),
            0,
            false,
        )?;
        (keys_id, values_id)
    };
    let query_id = alloc(&mut *plan, &[n_heads, head_dim])?;
    upload_f32(&mut *plan, query_id, &[n_heads, head_dim], &query_host)?;
    let gate_id = alloc(&mut *plan, &[n_heads, head_dim])?;
    upload_f32(&mut *plan, gate_id, &[n_heads, head_dim], &gate_host)?;
    let cells_id = alloc(&mut *plan, &[cells.len()])?;
    let mut cell_bytes = Vec::with_capacity(cells.len() * 4);
    for &cell in &cells {
        let value = u32::try_from(cell)
            .map_err(|_| ModelError::InvalidConfig("célula do indexador excede u32"))?;
        cell_bytes.extend_from_slice(&value.to_le_bytes());
    }
    plan.upload_region_bytes(cells_id, 0, &cell_bytes)?;
    let attn_out = qsa_plan::attend(
        &mut *plan, layer, query_id, gate_id, keys, values, cells_id, capacity,
    )?;
    plan.hc_combine(residual, attn_out, inject_id, n_embd)?;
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
    let mut inject_ffn_host = vec![0.0f32; hc_count];
    download_f32(&mut *plan, inject_ffn, &[hc_count], &mut inject_ffn_host)?;
    let mut router_host = vec![0.0f32; n_expert];
    download_f32(&mut *plan, router_logits, &[n_expert], &mut router_host)?;
    let mut shared_host = vec![0.0f32; n_embd];
    download_f32(&mut *plan, shared_down, &[n_embd], &mut shared_host)?;
    drop(plan);
    drop(attn_timer);
    cache.mark_qsa_layer_on_device(index);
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
            &inject_ffn_host,
            n_embd,
        )?;
    } else {
        *pending = Some((workspace.block.clone(), inject_ffn_host));
    }
    Ok(())
}
