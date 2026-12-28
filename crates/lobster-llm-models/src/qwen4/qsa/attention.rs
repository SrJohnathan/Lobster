//! Atenção GQA do Qwen4: caminho denso pelo backend e caminho escalar sobre
//! células selecionadas pelo indexador QSA.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

use super::super::math;
use super::super::qsa_cache::QsaCache;

/// Atenção GQA densa via backend sobre as posições `0..seq_len` do cache.
///
/// `query` tem `[n_heads, head_dim]`; a saída tem a mesma forma. Erros:
/// dimensões incompatíveis, cache inválido ou erro do backend.
pub(super) fn dense(
    backend: &dyn Backend,
    query: &[f32],
    cache: &QsaCache,
    seq_len: usize,
    n_heads: usize,
    scale: f32,
) -> Result<Vec<f32>, ModelError> {
    let head_dim = cache.head_dim();
    if query.len() != n_heads * head_dim || seq_len == 0 || seq_len > cache.capacity() {
        return Err(ModelError::InvalidConfig(
            "atenção QSA densa com dimensão ou posição inválida",
        ));
    }
    let query_tensor = Tensor::from_f32(Shape::new(vec![n_heads, head_dim]), query.to_vec())?;
    let mut output = Tensor::zeros_f32(Shape::new(vec![n_heads, head_dim]))?;
    backend.attention(
        &query_tensor,
        cache.keys(),
        cache.values(),
        seq_len,
        scale,
        &mut output,
    )?;
    let data = output
        .as_f32()
        .ok_or(ModelError::InvalidConfig("saída da atenção deve ser F32"))?;
    Ok(data.to_vec())
}

/// Atenção GQA escalar sobre uma lista explícita de posições do cache.
///
/// As posições em `selected` são atendidas na ordem dada; o softmax é
/// estável e a cabeça `h` usa a cabeça KV `h / (n_heads / n_kv_heads)`.
/// Erros: `selected` vazio ou fora da capacidade, ou dimensões inválidas.
pub(super) fn selected(
    query: &[f32],
    cache: &QsaCache,
    selected: &[usize],
    n_heads: usize,
    scale: f32,
) -> Result<Vec<f32>, ModelError> {
    let head_dim = cache.head_dim();
    let n_kv = cache.n_kv_heads();
    let capacity = cache.capacity();
    if query.len() != n_heads * head_dim
        || n_kv == 0
        || n_heads % n_kv != 0
        || selected.is_empty()
        || selected.iter().any(|&position| position >= capacity)
    {
        return Err(ModelError::InvalidConfig(
            "atenção QSA selecionada com dimensão ou célula inválida",
        ));
    }
    let keys = cache.key_data()?;
    let values = cache.value_data()?;
    let group = n_heads / n_kv;
    let mut output = vec![0.0f32; n_heads * head_dim];
    let mut scores = vec![0.0f32; selected.len()];
    #[cfg(target_arch = "x86_64")]
    if head_dim % 8 == 0 && super::super::simd::available() {
        // SAFETY: AVX2/FMA detectados, `head_dim` múltiplo de 8, `n_heads % n_kv
        // == 0` e `selected` já foi validado dentro da capacidade.
        unsafe {
            super::super::simd::selected_attention(
                query,
                keys,
                values,
                selected,
                n_heads,
                n_kv,
                head_dim,
                capacity,
                scale,
                &mut scores,
                &mut output,
            );
        }
        return Ok(output);
    }
    for head in 0..n_heads {
        let kv = head / group;
        let q = &query[head * head_dim..(head + 1) * head_dim];
        for (slot, &position) in selected.iter().enumerate() {
            let base = (kv * capacity + position) * head_dim;
            let key = &keys[base..base + head_dim];
            let dot: f32 = q.iter().zip(key).map(|(a, b)| a * b).sum();
            scores[slot] = dot * scale;
        }
        math::softmax_in_place(&mut scores);
        let out_head = &mut output[head * head_dim..(head + 1) * head_dim];
        for (slot, &position) in selected.iter().enumerate() {
            let weight = scores[slot];
            let base = (kv * capacity + position) * head_dim;
            let value = &values[base..base + head_dim];
            for (slot, &v) in out_head.iter_mut().zip(value) {
                *slot += weight * v;
            }
        }
    }
    Ok(output)
}
