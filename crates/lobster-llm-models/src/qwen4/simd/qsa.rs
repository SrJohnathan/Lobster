//! Kernels AVX2/FMA do núcleo QSA: atenção sobre células selecionadas e
//! pontuação de blocos do indexador.

use std::arch::x86_64::*;

use super::hsum_ps;
use crate::qwen4::math;

/// Atenção GQA sobre uma lista explícita de posições do cache em AVX2/FMA.
///
/// Mesma semântica de `qsa::attention::selected`: para cada cabeça calcula os
/// produtos escalares contra as chaves selecionadas, aplica softmax estável e
/// acumula os valores ponderados. A redução dos produtos escalares usa ordem
/// diferente da escalar (tolerância relativa nos testes).
///
/// # Safety
/// Requer AVX2/FMA, `head_dim % 8 == 0`, `n_kv > 0`, `n_heads % n_kv == 0`,
/// `query`/`out` com `n_heads * head_dim`, `keys`/`values` com
/// `n_kv * capacity * head_dim`, `scores` com pelo menos `selected.len()` e
/// todas as posições de `selected` menores que `capacity`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(in crate::qwen4) unsafe fn selected_attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    selected: &[usize],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let group = n_heads / n_kv;
    for head in 0..n_heads {
        let kv = head / group;
        let q = &query[head * head_dim..(head + 1) * head_dim];
        let kv_base = kv * capacity * head_dim;
        for (slot, &position) in selected.iter().enumerate() {
            let base = kv_base + position * head_dim;
            let key = &keys[base..base + head_dim];
            let mut acc = _mm256_setzero_ps();
            let mut index = 0usize;
            while index + 8 <= head_dim {
                // SAFETY: `index + 8 <= head_dim`; `q`, `key` e os buffers têm
                // os tamanhos do contrato.
                unsafe {
                    let qv = _mm256_loadu_ps(q.as_ptr().add(index));
                    let kv = _mm256_loadu_ps(key.as_ptr().add(index));
                    acc = _mm256_fmadd_ps(qv, kv, acc);
                }
                index += 8;
            }
            // SAFETY: AVX2/FMA garantidos pelo atributo da função.
            let dot = unsafe { hsum_ps(acc) };
            scores[slot] = dot * scale;
        }
        math::softmax_in_place(&mut scores[..selected.len()]);
        let out_head = &mut out[head * head_dim..(head + 1) * head_dim];
        out_head.fill(0.0);
        for (slot, &position) in selected.iter().enumerate() {
            let weight = scores[slot];
            let base = kv_base + position * head_dim;
            let value = &values[base..base + head_dim];
            let weight_v = _mm256_set1_ps(weight);
            let mut index = 0usize;
            while index + 8 <= head_dim {
                // SAFETY: `index + 8 <= head_dim`; `out_head` e `value` têm
                // `head_dim` valores e `out_head` é mutado por esta cabeça.
                unsafe {
                    let acc = _mm256_loadu_ps(out_head.as_ptr().add(index));
                    let v = _mm256_loadu_ps(value.as_ptr().add(index));
                    let updated = _mm256_fmadd_ps(weight_v, v, acc);
                    _mm256_storeu_ps(out_head.as_mut_ptr().add(index), updated);
                }
                index += 8;
            }
        }
    }
}

/// Pontuação de um bloco do indexador QSA em AVX2/FMA.
///
/// Soma `max(dot(query[head], pooled), 0) * scale` para todas as cabeças, como
/// o laço escalar de `Indexer::select_cells_from_query`. A redução usa ordem
/// diferente da escalar (tolerância relativa nos testes).
///
/// # Safety
/// Requer AVX2/FMA, `dim % 8 == 0`, `query` com `n_heads * dim` e `pooled`
/// com `dim` valores.
#[target_feature(enable = "avx2,fma")]
pub(in crate::qwen4) unsafe fn indexer_score(
    query: &[f32],
    pooled: &[f32],
    n_heads: usize,
    dim: usize,
    scale: f32,
) -> f32 {
    let mut score = 0.0f32;
    for head in 0..n_heads {
        let q = &query[head * dim..(head + 1) * dim];
        let mut acc = _mm256_setzero_ps();
        let mut index = 0usize;
        while index + 8 <= dim {
            // SAFETY: `index + 8 <= dim`; `q` e `pooled` têm `dim` valores.
            unsafe {
                let qv = _mm256_loadu_ps(q.as_ptr().add(index));
                let pv = _mm256_loadu_ps(pooled.as_ptr().add(index));
                acc = _mm256_fmadd_ps(qv, pv, acc);
            }
            index += 8;
        }
        // SAFETY: AVX2/FMA garantidos pelo atributo da função.
        let dot = unsafe { hsum_ps(acc) };
        score += dot.max(0.0) * scale;
    }
    score
}

#[cfg(test)]
mod tests {
    use super::super::available;
    use super::*;

    fn values(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
                (unit * 2.0 - 1.0) * 0.5
            })
            .collect()
    }

    #[test]
    fn atencao_selecionada_concorda_com_escalar() {
        if !available() {
            return;
        }
        let (n_heads, n_kv, head_dim, capacity) = (4usize, 2usize, 16usize, 12usize);
        let query = values(0x5101, n_heads * head_dim);
        let keys = values(0x5102, n_kv * capacity * head_dim);
        let vals = values(0x5103, n_kv * capacity * head_dim);
        let selected = [0usize, 3, 4, 7, 9, 11];
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut expected = vec![0.0f32; n_heads * head_dim];
        let mut scores = vec![0.0f32; selected.len()];
        let group = n_heads / n_kv;
        for head in 0..n_heads {
            let kv = head / group;
            let q = &query[head * head_dim..(head + 1) * head_dim];
            for (slot, &position) in selected.iter().enumerate() {
                let base = (kv * capacity + position) * head_dim;
                let dot: f32 = q
                    .iter()
                    .zip(&keys[base..base + head_dim])
                    .map(|(a, b)| a * b)
                    .sum();
                scores[slot] = dot * scale;
            }
            math::softmax_in_place(&mut scores);
            let out_head = &mut expected[head * head_dim..(head + 1) * head_dim];
            for (slot, &position) in selected.iter().enumerate() {
                let base = (kv * capacity + position) * head_dim;
                for (dim, out_slot) in out_head.iter_mut().enumerate() {
                    *out_slot += scores[slot] * vals[base + dim];
                }
            }
        }
        let mut actual = vec![0.0f32; n_heads * head_dim];
        let mut scratch = vec![0.0f32; selected.len()];
        // SAFETY: AVX2/FMA detectados, `head_dim % 8 == 0` e buffers completos.
        unsafe {
            selected_attention(
                &query,
                &keys,
                &vals,
                &selected,
                n_heads,
                n_kv,
                head_dim,
                capacity,
                scale,
                &mut scratch,
                &mut actual,
            );
        }
        for (a, e) in actual.iter().zip(&expected) {
            assert!((a - e).abs() <= 1e-4 * (1.0 + e.abs()), "{a} vs {e}");
        }
    }

    #[test]
    fn pontuacao_do_indexador_concorda_com_escalar() {
        if !available() {
            return;
        }
        for dim in [8usize, 16, 128] {
            let n_heads = 4usize;
            let query = values(0x5201, n_heads * dim);
            let pooled = values(0x5202, dim);
            let scale = 1.0 / (dim as f32).sqrt();
            let mut expected = 0.0f32;
            for head in 0..n_heads {
                let q = &query[head * dim..(head + 1) * dim];
                let dot: f32 = q.iter().zip(&pooled).map(|(a, b)| a * b).sum();
                expected += dot.max(0.0) * scale;
            }
            // SAFETY: AVX2/FMA detectados, `dim % 8 == 0` e buffers completos.
            let actual = unsafe { indexer_score(&query, &pooled, n_heads, dim, scale) };
            assert!(
                (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                "dim {dim}: {actual} vs {expected}"
            );
        }
    }
}
