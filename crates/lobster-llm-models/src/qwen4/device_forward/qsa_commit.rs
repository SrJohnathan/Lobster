//! Submissões de uma camada QSA no plano Vulkan.
//!
//! Quando todos os blocos completos do indexador cabem no `top_k`
//! (`blocks <= top_blocks`), a seleção de células é a identidade: as células
//! atendidas são as posições `0..=position` e a camada inteira roda em uma
//! única submissão (`single`). Acima disso, a seleção acontece no host com as
//! pontuações lidas do dispositivo e a camada gasta duas submissões (`two`):
//! a primeira grava o estado e pontua os blocos; a segunda atende as células
//! escolhidas.

use lobster_core_backend::{Backend, DevicePlan, DeviceTensorId};

use crate::error::ModelError;

use super::super::cache::Qwen4Cache;
use super::super::model::Qwen4Model;
use super::super::qsa::QsaLayer;
use super::super::workspace::Qwen4Workspace;
use super::{alloc, download_f32, hc_plan, qsa_plan, shared_expert_plan, upload_f32};

/// Valores que o host precisa de uma camada QSA depois das submissões.
pub(super) struct Downloaded {
    pub(super) residual: Vec<f32>,
    pub(super) mixed: Vec<f32>,
    pub(super) inject_ffn: Vec<f32>,
    pub(super) router: Vec<f32>,
    pub(super) shared: Vec<f32>,
}

/// Sobe o residual do host para um plano novo.
pub(super) fn upload_residual(
    plan: &mut dyn DevicePlan,
    n_embd: usize,
    hc_count: usize,
    residual_host: &[f32],
) -> Result<DeviceTensorId, ModelError> {
    let residual = alloc(plan, &[hc_count, n_embd])?;
    upload_f32(plan, residual, &[hc_count, n_embd], residual_host)?;
    Ok(residual)
}

// Baixa os cinco tensores lidos pelo host depois do commit.
#[allow(clippy::too_many_arguments)]
pub(super) fn download_common(
    plan: &mut dyn DevicePlan,
    n_embd: usize,
    hc_count: usize,
    n_expert: usize,
    residual: DeviceTensorId,
    mixed: DeviceTensorId,
    inject_ffn: DeviceTensorId,
    router_logits: DeviceTensorId,
    shared_down: DeviceTensorId,
) -> Result<Downloaded, ModelError> {
    let mut residual_host = vec![0.0f32; hc_count * n_embd];
    download_f32(plan, residual, &[hc_count, n_embd], &mut residual_host)?;
    let mut mixed_host = vec![0.0f32; n_embd];
    download_f32(plan, mixed, &[n_embd], &mut mixed_host)?;
    let mut inject_host = vec![0.0f32; hc_count];
    download_f32(plan, inject_ffn, &[hc_count], &mut inject_host)?;
    let mut router_host = vec![0.0f32; n_expert];
    download_f32(plan, router_logits, &[n_expert], &mut router_host)?;
    let mut shared_host = vec![0.0f32; n_embd];
    download_f32(plan, shared_down, &[n_embd], &mut shared_host)?;
    Ok(Downloaded {
        residual: residual_host,
        mixed: mixed_host,
        inject_ffn: inject_host,
        router: router_host,
        shared: shared_host,
    })
}

/// Registra o roteador e o especialista compartilhado da MoE e marca as cinco
/// leituras do host.
fn push_moe_tail(
    plan: &mut dyn DevicePlan,
    model: &Qwen4Model,
    index: usize,
    mixed: DeviceTensorId,
) -> Result<(DeviceTensorId, DeviceTensorId), ModelError> {
    let block = &model.weights.blocks[index];
    let n_expert = block.ffn.n_expert();
    let router_logits = alloc(plan, &[n_expert])?;
    plan.mat_vec_dense_exact(block.ffn.router(), mixed, router_logits)?;
    let shared_down = shared_expert_plan(plan, &block.ffn, mixed)?;
    Ok((router_logits, shared_down))
}

/// Camada QSA inteira em uma submissão (seleção identidade: atende o prefixo
/// `0..=position`). Devolve os tensores lidos pelo host.
#[allow(clippy::too_many_arguments)]
pub(super) fn single(
    model: &Qwen4Model,
    gpu: &dyn Backend,
    index: usize,
    layer: &QsaLayer,
    cache: &mut Qwen4Cache,
    workspace: &Qwen4Workspace,
    position: usize,
    capacity: usize,
) -> Result<Downloaded, ModelError> {
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let block = &model.weights.blocks[index];
    let cache_id = cache.device_id();
    let upload_state = !cache.qsa_layer_on_device(index);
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
    let attn_out = qsa_plan::attend_prefix(
        &mut *plan,
        layer,
        prepared.query,
        prepared.gate,
        keys,
        values,
        position + 1,
        capacity,
    )?;
    plan.hc_combine(residual, attn_out, inject, n_embd)?;
    let ffn_mix = hc_plan::mix(&mut *plan, &block.ffn_mix, residual)?;
    let inject_ffn = ffn_mix
        .inject
        .ok_or(ModelError::InvalidConfig("mixer HC de FFN sem injeção"))?;
    let (router_logits, shared_down) = push_moe_tail(&mut *plan, model, index, ffn_mix.mixed)?;
    plan.request_readback(residual)?;
    plan.request_readback(ffn_mix.mixed)?;
    plan.request_readback(inject_ffn)?;
    plan.request_readback(router_logits)?;
    plan.request_readback(shared_down)?;
    plan.commit()?;
    download_common(
        &mut *plan,
        n_embd,
        hc_count,
        block.ffn.n_expert(),
        residual,
        ffn_mix.mixed,
        inject_ffn,
        router_logits,
        shared_down,
    )
}

/// Camada QSA em duas submissões: a primeira termina com as pontuações dos
/// blocos lidas pelo host; a segunda reusa os buffers persistentes da camada e
/// atende as células escolhidas por [`qsa_plan::select_cells`].
#[allow(clippy::too_many_arguments)]
pub(super) fn two(
    model: &Qwen4Model,
    gpu: &dyn Backend,
    index: usize,
    layer: &QsaLayer,
    cache: &mut Qwen4Cache,
    workspace: &Qwen4Workspace,
    position: usize,
    capacity: usize,
) -> Result<Downloaded, ModelError> {
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let n_heads = layer.n_heads;
    let head_dim = layer.head_dim;
    let block = &model.weights.blocks[index];
    let cache_id = cache.device_id();
    let upload_state = !cache.qsa_layer_on_device(index);

    // Primeira submissão: estado do token (KV q4_0, chaves do indexador) e
    // pontuação dos blocos, com a query e o gate lidos de volta.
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
    let (router_logits, shared_down) = push_moe_tail(&mut *plan, model, index, ffn_mix.mixed)?;
    plan.request_readback(residual)?;
    plan.request_readback(ffn_mix.mixed)?;
    plan.request_readback(inject_ffn)?;
    plan.request_readback(router_logits)?;
    plan.request_readback(shared_down)?;
    plan.commit()?;
    download_common(
        &mut *plan,
        n_embd,
        hc_count,
        block.ffn.n_expert(),
        residual,
        ffn_mix.mixed,
        inject_ffn,
        router_logits,
        shared_down,
    )
}
