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
    let layer_keys = cache.keys();
    let layer_values = cache.values();
    backend.attention(
        &query_tensor,
        &layer_keys,
        &layer_values,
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
    if cache.is_quantized() {
        // Desquantiza só as células selecionadas para evitar varrer a
        // capacidade inteira (em 128k isso custa centenas de MiB por camada).
        let keys = cache.selected_keys_f32(selected)?;
        let values = cache.selected_values_f32(selected)?;
        let compact: Vec<usize> = (0..selected.len()).collect();
        return selected_f32(
            query,
            &keys,
            &values,
            &compact,
            n_heads,
            n_kv,
            head_dim,
            selected.len(),
            scale,
        );
    }
    if cache.is_compact() {
        // Converte apenas as células selecionadas para F32; o cache continua
        // compacto em F16.
        let keys = cache.key_f16_data()?;
        let values = cache.value_f16_data()?;
        let mut compact_keys = Vec::with_capacity(n_kv * selected.len() * head_dim);
        let mut compact_values = Vec::with_capacity(n_kv * selected.len() * head_dim);
        for kv in 0..n_kv {
            for &position in selected {
                let base = (kv * capacity + position) * head_dim;
                compact_keys.extend(keys[base..base + head_dim].iter().map(|v| v.to_f32()));
                compact_values.extend(values[base..base + head_dim].iter().map(|v| v.to_f32()));
            }
        }
        let compact_selected: Vec<usize> = (0..selected.len()).collect();
        return selected_f32(
            query,
            &compact_keys,
            &compact_values,
            &compact_selected,
            n_heads,
            n_kv,
            head_dim,
            selected.len(),
            scale,
        );
    }
    let keys = cache.key_data()?;
    let values = cache.value_data()?;
    selected_f32(
        query, keys, values, selected, n_heads, n_kv, head_dim, capacity, scale,
    )
}

// Executa a atenção selecionada sobre fatias F32 contíguas.
#[allow(clippy::too_many_arguments)]
fn selected_f32(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    selected: &[usize],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    scale: f32,
) -> Result<Vec<f32>, ModelError> {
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
                *slot = weight.mul_add(v, *slot);
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atencao_selecionada_q4_0_bate_com_f32() {
        use crate::kv_cache::KvCacheDtype;

        let (n_heads, n_kv, head_dim, capacity) = (4usize, 2usize, 32usize, 8usize);
        let values = |seed: u64, count: usize| -> Vec<f32> {
            let mut state = seed;
            (0..count)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((state >> 40) as u32) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * 0.4
                })
                .collect()
        };
        let mut wide =
            QsaCache::new_with_compact(n_kv, head_dim, 8, 2, capacity, false).expect("cache F32");
        let mut quantized = QsaCache::new_with_dtypes(
            n_kv,
            head_dim,
            8,
            2,
            capacity,
            KvCacheDtype::Q4_0,
            KvCacheDtype::Q4_0,
        )
        .expect("cache Q4_0");
        let keys = values(0xD4, n_kv * capacity * head_dim);
        let vals = values(0xE5, n_kv * capacity * head_dim);
        let row = n_kv * head_dim;
        for position in 0..capacity {
            let key_row = &keys[position * row..(position + 1) * row];
            let value_row = &vals[position * row..(position + 1) * row];
            wide.write_kv(position, key_row, value_row)
                .expect("write F32");
            quantized
                .write_kv(position, key_row, value_row)
                .expect("write Q4_0");
        }
        let query = values(0xF6, n_heads * head_dim);
        let cells = [0usize, 2, 5, 7];
        let scale = 1.0 / (head_dim as f32).sqrt();
        let expected = selected(&query, &wide, &cells, n_heads, scale).expect("F32");
        let actual = selected(&query, &quantized, &cells, n_heads, scale).expect("Q4_0");
        for (a, e) in actual.iter().zip(&expected) {
            assert!((a - e).abs() <= 0.1 * (1.0 + e.abs()), "{a} vs {e}");
        }
    }

    #[test]
    fn atencao_selecionada_compacta_bate_com_f32() {
        let (n_heads, n_kv, head_dim, capacity) = (4usize, 2usize, 16usize, 8usize);
        let values = |seed: u64, count: usize| -> Vec<f32> {
            let mut state = seed;
            (0..count)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((state >> 40) as u32) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * 0.4
                })
                .collect()
        };
        let mut wide =
            QsaCache::new_with_compact(n_kv, head_dim, 8, 2, capacity, false).expect("cache F32");
        let mut compact =
            QsaCache::new_with_compact(n_kv, head_dim, 8, 2, capacity, true).expect("cache F16");
        let keys = values(0xA1, n_kv * capacity * head_dim);
        let vals = values(0xB2, n_kv * capacity * head_dim);
        let row = n_kv * head_dim;
        for position in 0..capacity {
            wide.write_kv(
                position,
                &keys[position * row..(position + 1) * row],
                &vals[position * row..(position + 1) * row],
            )
            .expect("write F32");
            compact
                .write_kv(
                    position,
                    &keys[position * row..(position + 1) * row],
                    &vals[position * row..(position + 1) * row],
                )
                .expect("write F16");
        }
        let query = values(0xC3, n_heads * head_dim);
        let cells = [0usize, 2, 5, 7];
        let scale = 1.0 / (head_dim as f32).sqrt();
        let expected = selected(&query, &wide, &cells, n_heads, scale).expect("F32");
        let actual = selected(&query, &compact, &cells, n_heads, scale).expect("F16");
        for (a, e) in actual.iter().zip(&expected) {
            assert!((a - e).abs() <= 3e-3 * (1.0 + e.abs()), "{a} vs {e}");
        }
    }
}
