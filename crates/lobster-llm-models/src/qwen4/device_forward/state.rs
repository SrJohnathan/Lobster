//! Sincronização do estado recorrente (delta net e QSA) entre dispositivo e
//! host.
//!
//! Depois de um passo no plano Vulkan, o estado delta net e o estado QSA
//! (KV q4_0 e chaves do indexador) vivem só no dispositivo (os buffers
//! persistentes do contexto). Quando o caminho CPU precisa deles — lote de
//! prefill no híbrido ou queda para o caminho F1 — este módulo lê tudo em um
//! único commit.

use lobster_core_backend::{Backend, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::error::ModelError;

use super::super::blocks::AttentionWeights;
use super::super::cache::Qwen4Cache;
use super::super::model::Qwen4Model;
use super::super::mtp_cache::Qwen4MtpCache;

/// Traz ao host os estados delta net e QSA que só existem no dispositivo.
///
/// Retorna sem trabalho quando o host já é a cópia válida. Um único commit lê
/// histórico/estado das camadas lineares, K/V q4_0 e chaves do indexador das
/// camadas QSA e atualiza o cache do host. Erros: backend sem plano, estado
/// ausente no dispositivo (cache evictado) ou falha de leitura.
pub(crate) fn pull_device_state(
    model: &Qwen4Model,
    gpu: &dyn Backend,
    cache: &mut Qwen4Cache,
) -> Result<(), ModelError> {
    if cache.device_state_host_valid() {
        return Ok(());
    }
    let mut delta_layers = Vec::new();
    let mut qsa_layers = Vec::new();
    for (index, block) in model.weights.blocks.iter().enumerate() {
        match block.attn {
            AttentionWeights::Delta(_) if cache.delta_layer_on_device(index) => {
                delta_layers.push(index);
            }
            AttentionWeights::Qsa(_) if cache.qsa_layer_on_device(index) => {
                qsa_layers.push(index);
            }
            _ => {}
        }
    }
    if delta_layers.is_empty() && qsa_layers.is_empty() {
        cache.mark_delta_host_valid();
        cache.mark_qsa_host_valid();
        return Ok(());
    }
    let Some(mut plan) = gpu.begin_device_plan()? else {
        return Err(ModelError::InvalidConfig(
            "estado recorrente só existe no dispositivo e o backend não oferece plano",
        ));
    };
    let cache_id = cache.device_id();
    let mut delta_jobs: Vec<(usize, DeviceTensorId, DeviceTensorId)> =
        Vec::with_capacity(delta_layers.len());
    for index in delta_layers {
        let delta = cache.delta_mut(index)?;
        let (history, state) =
            plan.attach_delta_state(cache_id, index, delta.history(), delta.state(), false)?;
        plan.request_readback(history)?;
        plan.request_readback(state)?;
        delta_jobs.push((index, history, state));
    }
    // (camada, K, V, cru, agrupado, n_kv, capacidade, head_dim, dim, blocos)
    type QsaJob = (
        usize,
        DeviceTensorId,
        DeviceTensorId,
        DeviceTensorId,
        DeviceTensorId,
        usize,
        usize,
        usize,
        usize,
        usize,
    );
    let mut qsa_jobs: Vec<QsaJob> = Vec::with_capacity(qsa_layers.len());
    for index in qsa_layers {
        let layer_cache = cache.qsa_mut(index)?;
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (keys_id, values_id, raw_id, pooled_id) = plan.attach_qsa_state(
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
        for id in [keys_id, values_id, raw_id, pooled_id] {
            plan.request_readback(id)?;
        }
        qsa_jobs.push((
            index,
            keys_id,
            values_id,
            raw_id,
            pooled_id,
            layer_cache.n_kv_heads(),
            layer_cache.capacity(),
            layer_cache.head_dim(),
            layer_cache.indexer_dim(),
            layer_cache.max_blocks(),
        ));
    }
    plan.commit()?;
    for (index, history_id, state_id) in delta_jobs {
        let (history_len, state_len) = {
            let delta = cache.delta_mut(index)?;
            (delta.history().len(), delta.state().len())
        };
        let mut history = Tensor::zeros_f32(Shape::new(vec![history_len]))?;
        let mut state = Tensor::zeros_f32(Shape::new(vec![state_len]))?;
        plan.read_output(history_id, &mut history)?;
        plan.read_output(state_id, &mut state)?;
        let history_values = history
            .as_f32()
            .ok_or(ModelError::InvalidConfig("histórico da conv deve ser F32"))?;
        let state_values = state
            .as_f32()
            .ok_or(ModelError::InvalidConfig("estado delta net deve ser F32"))?;
        cache
            .delta_mut(index)?
            .restore(history_values, state_values)?;
    }
    cache.mark_delta_host_valid();
    for (index, keys_id, values_id, raw_id, pooled_id, n_kv, capacity, head_dim, dim, blocks) in
        qsa_jobs
    {
        let shape = Shape::new(vec![n_kv, capacity, head_dim]);
        let kv_bytes = n_kv * capacity * (head_dim / 32) * 18;
        let mut keys = Tensor::from_quantized(DType::Q4_0, shape.clone(), vec![0u8; kv_bytes])?;
        let mut values = Tensor::from_quantized(DType::Q4_0, shape, vec![0u8; kv_bytes])?;
        plan.read_output(keys_id, &mut keys)?;
        plan.read_output(values_id, &mut values)?;
        let mut raw = Tensor::zeros_f32(Shape::new(vec![capacity, dim]))?;
        let mut pooled = Tensor::zeros_f32(Shape::new(vec![blocks, dim]))?;
        plan.read_output(raw_id, &mut raw)?;
        plan.read_output(pooled_id, &mut pooled)?;
        let raw_values = raw.as_f32().ok_or(ModelError::InvalidConfig(
            "chaves cruas do indexador devem ser F32",
        ))?;
        let pooled_values = pooled.as_f32().ok_or(ModelError::InvalidConfig(
            "chaves agrupadas do indexador devem ser F32",
        ))?;
        let keys_data = keys
            .as_bytes()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser q4_0"))?
            .to_vec();
        let values_data = values
            .as_bytes()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser q4_0"))?
            .to_vec();
        let layer_cache = cache.qsa_mut(index)?;
        {
            let (keys_dst, values_dst) = layer_cache.kv_tensors_mut();
            keys_dst
                .as_bytes_mut()
                .ok_or(ModelError::InvalidConfig("cache KV deve ser q4_0"))?
                .copy_from_slice(&keys_data);
            values_dst
                .as_bytes_mut()
                .ok_or(ModelError::InvalidConfig("cache KV deve ser q4_0"))?
                .copy_from_slice(&values_data);
        }
        layer_cache.restore_index(raw_values, pooled_values)?;
    }
    cache.mark_qsa_host_valid();
    Ok(())
}

/// Traz ao host o estado QSA do bloco MTP que só existe no dispositivo.
///
/// Lê K/V q4_0 e as chaves cruas/agrupadas do indexador dos buffers
/// persistentes da camada `n_layers` em um único commit, como a parte QSA de
/// [`pull_device_state`]. Retorna sem trabalho quando o host já é a cópia
/// válida. Erros: modelo sem bloco MTP, backend sem plano, estado ausente no
/// dispositivo (cache evictado) ou falha de leitura.
pub(crate) fn pull_mtp_state(
    model: &Qwen4Model,
    gpu: &dyn Backend,
    cache: &mut Qwen4MtpCache,
) -> Result<(), ModelError> {
    if !cache.qsa_on_device() {
        return Ok(());
    }
    if model.weights.mtp.is_none() {
        return Err(ModelError::InvalidConfig(
            "modelo sem bloco MTP para ler o estado do dispositivo",
        ));
    }
    let Some(mut plan) = gpu.begin_device_plan()? else {
        return Err(ModelError::InvalidConfig(
            "estado QSA do MTP só existe no dispositivo e o backend não oferece plano",
        ));
    };
    let index = model.config().n_layers;
    let (keys_id, values_id, raw_id, pooled_id) = {
        let device_id = cache.device_id();
        let layer_cache = cache.qsa_mut();
        let (keys_t, values_t) = layer_cache.kv_tensors();
        plan.attach_qsa_state(
            device_id,
            index,
            keys_t,
            values_t,
            &[],
            &[],
            layer_cache.indexer_dim(),
            layer_cache.kpool(),
            0,
            false,
        )?
    };
    for id in [keys_id, values_id, raw_id, pooled_id] {
        plan.request_readback(id)?;
    }
    plan.commit()?;
    let (n_kv, capacity, head_dim, dim, blocks) = {
        let layer_cache = cache.qsa_mut();
        (
            layer_cache.n_kv_heads(),
            layer_cache.capacity(),
            layer_cache.head_dim(),
            layer_cache.indexer_dim(),
            layer_cache.max_blocks(),
        )
    };
    let shape = Shape::new(vec![n_kv, capacity, head_dim]);
    let kv_bytes = n_kv * capacity * (head_dim / 32) * 18;
    let mut keys = Tensor::from_quantized(DType::Q4_0, shape.clone(), vec![0u8; kv_bytes])?;
    let mut values = Tensor::from_quantized(DType::Q4_0, shape, vec![0u8; kv_bytes])?;
    plan.read_output(keys_id, &mut keys)?;
    plan.read_output(values_id, &mut values)?;
    let mut raw = Tensor::zeros_f32(Shape::new(vec![capacity, dim]))?;
    let mut pooled = Tensor::zeros_f32(Shape::new(vec![blocks, dim]))?;
    plan.read_output(raw_id, &mut raw)?;
    plan.read_output(pooled_id, &mut pooled)?;
    let raw_values = raw.as_f32().ok_or(ModelError::InvalidConfig(
        "chaves cruas do indexador devem ser F32",
    ))?;
    let pooled_values = pooled.as_f32().ok_or(ModelError::InvalidConfig(
        "chaves agrupadas do indexador devem ser F32",
    ))?;
    let keys_data = keys
        .as_bytes()
        .ok_or(ModelError::InvalidConfig("cache KV deve ser q4_0"))?
        .to_vec();
    let values_data = values
        .as_bytes()
        .ok_or(ModelError::InvalidConfig("cache KV deve ser q4_0"))?
        .to_vec();
    let layer_cache = cache.qsa_mut();
    {
        let (keys_dst, values_dst) = layer_cache.kv_tensors_mut();
        keys_dst
            .as_bytes_mut()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser q4_0"))?
            .copy_from_slice(&keys_data);
        values_dst
            .as_bytes_mut()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser q4_0"))?
            .copy_from_slice(&values_data);
    }
    layer_cache.restore_index(raw_values, pooled_values)?;
    cache.mark_qsa_host_valid();
    Ok(())
}

/// Traz ao host os estados que só existem no dispositivo (delta net e QSA).
///
/// Nome mantido para os testes e chamadas da F2; equivale a
/// [`pull_device_state`].
#[cfg(test)]
pub(crate) fn pull_delta_state(
    model: &Qwen4Model,
    gpu: &dyn Backend,
    cache: &mut Qwen4Cache,
) -> Result<(), ModelError> {
    pull_device_state(model, gpu, cache)
}
