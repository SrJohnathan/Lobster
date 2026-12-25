//! Forward Llama usando um plano de execução residente no dispositivo.
//!
//! Este caminho é opcional: quando `Backend::begin_device_plan` retorna `None`,
//! o modelo continua usando as operações síncronas tradicionais. Quando há
//! plano, as ativações e o KV cache ficam em buffers do dispositivo durante
//! todas as camadas e apenas logits e os K/V novos voltam ao host no final.

use lobster_core_backend::{Backend, DevicePlan, DeviceTensorId, RopeParams};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::kv_cache::KvCache;
use crate::llama::LlamaModel;

/// Aloca um tensor F32 residente com as dimensões informadas.
fn alloc_f32(plan: &mut dyn DevicePlan, dims: &[usize]) -> Result<DeviceTensorId, ModelError> {
    Ok(plan.alloc(Shape::new(dims.to_vec()), DType::F32)?)
}

/// Monta os parâmetros de RoPE para uma posição e quantidade de cabeças.
fn rope_params(config: &LlamaConfig, position: usize, n_heads: usize) -> RopeParams {
    RopeParams {
        position,
        n_heads,
        head_dim: config.head_dim,
        rope_dim: config.rope_dim,
        freq_base: config.rope_theta,
        rope_type: config.rope_type(),
    }
}

/// Tenta executar o forward de um token pelo plano do dispositivo.
///
/// Retorna `Ok(false)` quando o backend não oferece plano residente; nesse
/// caso nenhum tensor foi alocado e o chamador deve usar o caminho síncrono.
pub(crate) fn forward_token_plan(
    model: &LlamaModel,
    backend: &dyn Backend,
    token: usize,
    cache: &mut KvCache,
    output_weight: &Tensor,
    logits: &mut Tensor,
) -> Result<bool, ModelError> {
    let Some(mut plan) = backend.begin_device_plan()? else {
        return Ok(false);
    };
    let config = &model.config;
    let position = cache.len();
    let head_dim = config.head_dim;
    let n_heads = config.n_heads;
    let n_kv = config.n_kv_heads;
    let q_len = n_heads * head_dim;
    let kv_len = n_kv * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let n_layers = model.weights.layers.len();

    let mut x = alloc_f32(&mut *plan, &[config.n_embd])?;
    let mut norm = alloc_f32(&mut *plan, &[config.n_embd])?;
    let projected = alloc_f32(&mut *plan, &[config.n_embd])?;
    let q = alloc_f32(&mut *plan, &[q_len])?;
    let attn_out = alloc_f32(&mut *plan, &[q_len])?;
    let gate = alloc_f32(&mut *plan, &[config.n_ffn])?;
    let up = alloc_f32(&mut *plan, &[config.n_ffn])?;
    let ffn = alloc_f32(&mut *plan, &[config.n_ffn])?;

    let mut kv_caches = Vec::with_capacity(n_layers);
    let mut kv_outputs = Vec::with_capacity(n_layers);
    let cache_id = cache.device_id();
    for layer_index in 0..n_layers {
        let (keys, values) = plan.attach_kv_cache(
            cache_id,
            layer_index,
            cache.keys(layer_index),
            cache.values(layer_index),
            position,
        )?;
        let k = alloc_f32(&mut *plan, &[kv_len])?;
        let v = alloc_f32(&mut *plan, &[kv_len])?;
        kv_caches.push((keys, values));
        kv_outputs.push((k, v));
    }

    plan.embedding(&model.weights.token_embd, token, x)?;
    for (layer_index, layer) in model.weights.layers.iter().enumerate() {
        plan.rms_norm(x, &layer.attn_norm, config.rms_epsilon, norm)?;
        plan.mat_vec(&layer.attn_q, norm, q)?;
        let (k, v) = kv_outputs[layer_index];
        plan.mat_vec(&layer.attn_k, norm, k)?;
        plan.mat_vec(&layer.attn_v, norm, v)?;
        if let Some(bias) = &layer.attn_q_bias {
            plan.add_bias_in_place(q, bias)?;
        }
        if let Some(bias) = &layer.attn_k_bias {
            plan.add_bias_in_place(k, bias)?;
        }
        if let Some(bias) = &layer.attn_v_bias {
            plan.add_bias_in_place(v, bias)?;
        }

        plan.reshape(q, Shape::new(vec![n_heads, head_dim]))?;
        plan.reshape(k, Shape::new(vec![n_kv, head_dim]))?;
        plan.reshape(v, Shape::new(vec![n_kv, head_dim]))?;
        plan.rope(q, rope_params(config, position, n_heads))?;
        plan.rope(k, rope_params(config, position, n_kv))?;
        let (keys, values) = kv_caches[layer_index];
        plan.append_kv(keys, values, k, v, position, 1)?;

        plan.reshape(attn_out, Shape::new(vec![n_heads, head_dim]))?;
        plan.attention(q, keys, values, position + 1, scale, attn_out)?;
        plan.reshape(q, Shape::new(vec![q_len]))?;
        plan.reshape(attn_out, Shape::new(vec![q_len]))?;

        plan.mat_vec(&layer.attn_output, attn_out, projected)?;
        plan.add(x, projected, norm)?;
        std::mem::swap(&mut x, &mut norm);

        plan.rms_norm(x, &layer.ffn_norm, config.rms_epsilon, norm)?;
        plan.mat_vec(&layer.ffn_gate, norm, gate)?;
        plan.mat_vec(&layer.ffn_up, norm, up)?;
        plan.swiglu(gate, up, ffn)?;
        plan.mat_vec(&layer.ffn_down, ffn, projected)?;
        plan.add(x, projected, norm)?;
        std::mem::swap(&mut x, &mut norm);
    }

    plan.rms_norm(x, &model.weights.output_norm, config.rms_epsilon, norm)?;
    let logits_id = alloc_f32(&mut *plan, &[config.n_vocab])?;
    plan.mat_vec(output_weight, norm, logits_id)?;
    for &(k, v) in &kv_outputs {
        plan.request_readback(k)?;
        plan.request_readback(v)?;
    }
    plan.request_readback(logits_id)?;
    plan.commit()?;

    let mut k_scratch = Tensor::zeros_f32(Shape::new(vec![n_kv, head_dim]))?;
    let mut v_scratch = Tensor::zeros_f32(Shape::new(vec![n_kv, head_dim]))?;
    for (layer_index, &(k, v)) in kv_outputs.iter().enumerate() {
        plan.read_output(k, &mut k_scratch)?;
        plan.read_output(v, &mut v_scratch)?;
        cache.write(layer_index, position, &k_scratch, &v_scratch)?;
    }
    plan.read_output(logits_id, logits)?;
    cache.advance()?;
    Ok(true)
}

/// Tenta executar o forward de um lote de prefill pelo plano do dispositivo.
///
/// Retorna `Ok(false)` quando o backend não oferece plano residente.
pub(crate) fn forward_batch_plan(
    model: &LlamaModel,
    backend: &dyn Backend,
    tokens: &[u32],
    cache: &mut KvCache,
    output_weight: &Tensor,
    logits: &mut Tensor,
) -> Result<bool, ModelError> {
    let Some(mut plan) = backend.begin_device_plan()? else {
        return Ok(false);
    };
    let config = &model.config;
    let batch = tokens.len();
    let start_position = cache.len();
    let head_dim = config.head_dim;
    let n_heads = config.n_heads;
    let n_kv = config.n_kv_heads;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let n_layers = model.weights.layers.len();

    let mut x = alloc_f32(&mut *plan, &[batch, config.n_embd])?;
    let mut norm = alloc_f32(&mut *plan, &[batch, config.n_embd])?;
    let projected = alloc_f32(&mut *plan, &[batch, config.n_embd])?;
    let q = alloc_f32(&mut *plan, &[batch, q_dim])?;
    let attn_out = alloc_f32(&mut *plan, &[batch, q_dim])?;
    let gate = alloc_f32(&mut *plan, &[batch, config.n_ffn])?;
    let up = alloc_f32(&mut *plan, &[batch, config.n_ffn])?;
    let ffn = alloc_f32(&mut *plan, &[batch, config.n_ffn])?;

    let mut kv_caches = Vec::with_capacity(n_layers);
    let mut kv_outputs = Vec::with_capacity(n_layers);
    let cache_id = cache.device_id();
    for layer_index in 0..n_layers {
        let (keys, values) = plan.attach_kv_cache(
            cache_id,
            layer_index,
            cache.keys(layer_index),
            cache.values(layer_index),
            start_position,
        )?;
        let k = alloc_f32(&mut *plan, &[batch, kv_dim])?;
        let v = alloc_f32(&mut *plan, &[batch, kv_dim])?;
        kv_caches.push((keys, values));
        kv_outputs.push((k, v));
    }

    plan.embedding_batch(&model.weights.token_embd, tokens, x)?;
    for (layer_index, layer) in model.weights.layers.iter().enumerate() {
        plan.rms_norm_batch(x, &layer.attn_norm, config.rms_epsilon, norm)?;
        plan.mat_mul(&layer.attn_q, norm, q)?;
        let (k, v) = kv_outputs[layer_index];
        plan.mat_mul(&layer.attn_k, norm, k)?;
        plan.mat_mul(&layer.attn_v, norm, v)?;
        if let Some(bias) = &layer.attn_q_bias {
            plan.add_bias_in_place(q, bias)?;
        }
        if let Some(bias) = &layer.attn_k_bias {
            plan.add_bias_in_place(k, bias)?;
        }
        if let Some(bias) = &layer.attn_v_bias {
            plan.add_bias_in_place(v, bias)?;
        }

        let q_shape = Shape::new(vec![batch, n_heads, head_dim]);
        let kv_shape = Shape::new(vec![batch, n_kv, head_dim]);
        plan.reshape(q, q_shape)?;
        plan.reshape(k, kv_shape.clone())?;
        plan.reshape(v, kv_shape)?;
        plan.rope_batch(q, rope_params(config, start_position, n_heads))?;
        plan.rope_batch(k, rope_params(config, start_position, n_kv))?;
        let (keys, values) = kv_caches[layer_index];
        plan.append_kv(keys, values, k, v, start_position, batch)?;

        let q_shape = Shape::new(vec![batch, n_heads, head_dim]);
        plan.reshape(attn_out, q_shape)?;
        plan.attention_batch(q, keys, values, start_position, scale, attn_out)?;
        plan.reshape(q, Shape::new(vec![batch, q_dim]))?;
        plan.reshape(attn_out, Shape::new(vec![batch, q_dim]))?;

        plan.mat_mul(&layer.attn_output, attn_out, projected)?;
        plan.add(x, projected, norm)?;
        std::mem::swap(&mut x, &mut norm);

        plan.rms_norm_batch(x, &layer.ffn_norm, config.rms_epsilon, norm)?;
        plan.mat_mul(&layer.ffn_gate, norm, gate)?;
        plan.mat_mul(&layer.ffn_up, norm, up)?;
        plan.swiglu(gate, up, ffn)?;
        plan.mat_mul(&layer.ffn_down, ffn, projected)?;
        plan.add(x, projected, norm)?;
        std::mem::swap(&mut x, &mut norm);
    }

    let last_x = alloc_f32(&mut *plan, &[config.n_embd])?;
    let last_offset = (batch - 1) * config.n_embd * 4;
    plan.copy_region(x, last_offset, last_x, 0, config.n_embd * 4)?;
    let norm_last = alloc_f32(&mut *plan, &[config.n_embd])?;
    plan.rms_norm(
        last_x,
        &model.weights.output_norm,
        config.rms_epsilon,
        norm_last,
    )?;
    let logits_id = alloc_f32(&mut *plan, &[config.n_vocab])?;
    plan.mat_vec(output_weight, norm_last, logits_id)?;
    for &(k, v) in &kv_outputs {
        plan.request_readback(k)?;
        plan.request_readback(v)?;
    }
    plan.request_readback(logits_id)?;
    plan.commit()?;

    let mut k_scratch = Tensor::zeros_f32(Shape::new(vec![batch, n_kv, head_dim]))?;
    let mut v_scratch = Tensor::zeros_f32(Shape::new(vec![batch, n_kv, head_dim]))?;
    for (layer_index, &(k, v)) in kv_outputs.iter().enumerate() {
        plan.read_output(k, &mut k_scratch)?;
        plan.read_output(v, &mut v_scratch)?;
        cache.write_batch(layer_index, start_position, &k_scratch, &v_scratch, batch)?;
    }
    plan.read_output(logits_id, logits)?;
    cache.advance_by(batch)?;
    Ok(true)
}
