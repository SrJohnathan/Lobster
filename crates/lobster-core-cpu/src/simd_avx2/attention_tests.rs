//! Testes dos kernels vetorizados de atenção contra uma referência escalar.

use super::*;

/// Referência escalar com `f32::exp` para comparar com o kernel AVX2.
#[allow(clippy::too_many_arguments)]
fn reference(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    batch: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    start_position: usize,
    window: Option<usize>,
    scale: f32,
) -> Vec<f32> {
    let group = n_heads / n_kv;
    let mut output = vec![0.0f32; batch * n_heads * head_dim];
    for token in 0..batch {
        let seq_len = start_position + token + 1;
        let first = window.map_or(0, |limit| seq_len.saturating_sub(limit));
        for h in 0..n_heads {
            let kv_base = ((h / group) * capacity + first) * head_dim;
            let q_base = (token * n_heads + h) * head_dim;
            let mut scores: Vec<f32> = (first..seq_len)
                .map(|position| {
                    let k_base = kv_base + (position - first) * head_dim;
                    let dot: f32 = (0..head_dim)
                        .map(|dim| query[q_base + dim] * keys[k_base + dim])
                        .sum();
                    dot * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for score in &mut scores {
                *score = (*score - max).exp();
                sum += *score;
            }
            for score in &mut scores {
                *score /= sum;
            }
            for dim in 0..head_dim {
                let mut acc = 0.0f32;
                for (position, &weight) in scores.iter().enumerate() {
                    acc += weight * values[kv_base + position * head_dim + dim];
                }
                output[q_base + dim] = acc;
            }
        }
    }
    output
}

fn fixture(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            unit * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn atencao_vetorizada_concorda_com_referencia() {
    if !crate::simd_avx2::available() {
        return;
    }
    for head_dim in [1usize, 2, 7, 8, 16, 33, 64, 96] {
        let (n_heads, n_kv, capacity, batch, start) = (4usize, 2usize, 12usize, 3usize, 2usize);
        let query = fixture(batch * n_heads * head_dim, 0x100 + head_dim as u64);
        let keys = fixture(n_kv * capacity * head_dim, 0x200 + head_dim as u64);
        let values = fixture(n_kv * capacity * head_dim, 0x300 + head_dim as u64);
        let expected = reference(
            &query, &keys, &values, batch, n_heads, n_kv, head_dim, capacity, start, None, 0.37,
        );
        let mut output = vec![0.0f32; expected.len()];
        // SAFETY: AVX2/FMA detectados e os buffers cobrem as formas.
        unsafe {
            attention_batch_f32(
                &query,
                &keys,
                &values,
                &mut output,
                batch,
                n_heads,
                n_kv,
                head_dim,
                capacity,
                start,
                None,
                0.37,
            );
        }
        for (index, (actual, reference)) in output.iter().zip(&expected).enumerate() {
            let tolerance = 2e-5 * (1.0 + reference.abs());
            assert!(
                (actual - reference).abs() <= tolerance,
                "head_dim={head_dim} índice {index}: {actual} vs {reference}"
            );
        }
    }
}

#[test]
fn query_unica_usa_seq_len_completo() {
    if !crate::simd_avx2::available() {
        return;
    }
    let (n_heads, n_kv, head_dim, capacity, seq_len) = (4usize, 2usize, 64usize, 16usize, 11usize);
    let query = fixture(n_heads * head_dim, 0x400);
    let keys = fixture(n_kv * capacity * head_dim, 0x500);
    let values = fixture(n_kv * capacity * head_dim, 0x600);
    let expected = reference(
        &query,
        &keys,
        &values,
        1,
        n_heads,
        n_kv,
        head_dim,
        capacity,
        seq_len - 1,
        None,
        0.125,
    );
    let mut output = vec![0.0f32; expected.len()];
    // SAFETY: AVX2/FMA detectados e os buffers cobrem as formas.
    unsafe {
        attention_f32(
            &query,
            &keys,
            &values,
            &mut output,
            n_heads,
            n_kv,
            head_dim,
            capacity,
            seq_len,
            None,
            0.125,
        );
    }
    for (actual, reference) in output.iter().zip(&expected) {
        let tolerance = 2e-5 * (1.0 + reference.abs());
        assert!(
            (actual - reference).abs() <= tolerance,
            "{actual} vs {reference}"
        );
    }
}

#[test]
fn decode_paralelo_divide_posicoes_e_concorda_com_referencia() {
    if !crate::simd_avx2::available() {
        return;
    }
    let pool = SpinPool::new(3).expect("pool de teste");
    // Casos do decode: grupo MQA e GQA, com e sem janela, incluindo
    // posições suficientes para todas as threads do pool.
    let cases = [
        (8usize, 1usize, None),
        (8usize, 1usize, Some(7usize)),
        (4usize, 2usize, None),
        (4usize, 2usize, Some(5usize)),
    ];
    for (n_heads, n_kv, window) in cases {
        for head_dim in [3usize, 17, 64] {
            let (capacity, start) = (12usize, 10usize);
            let query = fixture(n_heads * head_dim, 0xa00 + head_dim as u64);
            let keys = fixture(n_kv * capacity * head_dim, 0xb00 + head_dim as u64);
            let values = fixture(n_kv * capacity * head_dim, 0xc00 + head_dim as u64);
            let expected = reference(
                &query, &keys, &values, 1, n_heads, n_kv, head_dim, capacity, start, window, 0.19,
            );
            let mut output = vec![0.0f32; expected.len()];
            // SAFETY: AVX2/FMA detectados e os buffers cobrem as formas.
            unsafe {
                attention_pool_f32(
                    &query,
                    &keys,
                    &values,
                    &mut output,
                    n_heads,
                    n_kv,
                    head_dim,
                    capacity,
                    start + 1,
                    window,
                    0.19,
                    &pool,
                );
            }
            for (index, (actual, reference)) in output.iter().zip(&expected).enumerate() {
                let tolerance = 2e-5 * (1.0 + reference.abs());
                assert!(
                    (actual - reference).abs() <= tolerance,
                    "heads={n_heads} kv={n_kv} window={window:?} head_dim={head_dim} \
                     índice {index}: {actual} vs {reference}"
                );
            }
        }
    }
}

#[test]
fn grupo_mqa_com_janela_concorda_com_referencia() {
    if !crate::simd_avx2::available() {
        return;
    }
    // Caso do Gemma 4: oito cabeças de consulta compartilham uma cabeça KV.
    for head_dim in [3usize, 17, 64] {
        let (n_heads, n_kv, capacity, batch, start, window) =
            (8usize, 1usize, 12usize, 4usize, 7usize, Some(5usize));
        let query = fixture(batch * n_heads * head_dim, 0x700 + head_dim as u64);
        let keys = fixture(n_kv * capacity * head_dim, 0x800 + head_dim as u64);
        let values = fixture(n_kv * capacity * head_dim, 0x900 + head_dim as u64);
        let expected = reference(
            &query, &keys, &values, batch, n_heads, n_kv, head_dim, capacity, start, window, 0.21,
        );
        let mut output = vec![0.0f32; expected.len()];
        // SAFETY: AVX2/FMA detectados e os buffers cobrem as formas.
        unsafe {
            attention_batch_f32(
                &query,
                &keys,
                &values,
                &mut output,
                batch,
                n_heads,
                n_kv,
                head_dim,
                capacity,
                start,
                window,
                0.21,
            );
        }
        for (index, (actual, reference)) in output.iter().zip(&expected).enumerate() {
            let tolerance = 2e-5 * (1.0 + reference.abs());
            assert!(
                (actual - reference).abs() <= tolerance,
                "head_dim={head_dim} índice {index}: {actual} vs {reference}"
            );
        }
    }
}
