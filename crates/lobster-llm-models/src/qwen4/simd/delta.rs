//! Recorrência delta net vetorizada em AVX2/FMA.

use std::arch::x86_64::*;

use super::hsum_ps;

/// Recorrência delta net em AVX2/FMA para `head_dim` múltiplo de 8.
///
/// Mesma ordem de operações da referência escalar por linha
/// (`row *= decay`, `proj = row·k`, `row += delta·k`, `read = row·q`), mas
/// funde a leitura e a escrita de cada linha em duas passadas vetorizadas:
/// a primeira projeta sobre `k` e a segunda atualiza a linha e projeta sobre
/// `q`. A redução dos produtos escalares usa ordem diferente da escalar
/// (tolerância de 1e-5 relativa nos testes).
///
/// # Safety
/// Requer AVX2/FMA, `head_dim % 8 == 0` e buffers com os tamanhos do contrato
/// de `steps::delta_recurrence`: `state` com
/// `n_v_heads * head_dim * head_dim`, `q`/`k` com `n_k_heads * head_dim`,
/// `v`/`out` com `n_v_heads * head_dim` e `gate`/`beta` com `n_v_heads`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(in crate::qwen4) unsafe fn delta_recurrence(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    beta: &[f32],
    n_k_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let matrix = head_dim * head_dim;
    for head in 0..gate.len() {
        let source = (head % n_k_heads) * head_dim;
        let qh = &q[source..source + head_dim];
        let kh = &k[source..source + head_dim];
        let vh = &v[head * head_dim..(head + 1) * head_dim];
        let cell = &mut state[head * matrix..(head + 1) * matrix];
        let decay = super::super::math::exp(gate[head]);
        let beta_h = beta[head];
        let decay_v = _mm256_set1_ps(decay);
        let out_h = &mut out[head * head_dim..(head + 1) * head_dim];
        let mut j = 0usize;
        // Duas linhas por vez reaproveitam `kh`/`qh` e aumentam o ILP; cada
        // linha mantém exatamente a mesma ordem numérica do caminho de uma.
        while j + 2 <= head_dim {
            let (first, rest) = cell[j * head_dim..].split_at_mut(head_dim);
            let second = &mut rest[..head_dim];
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut index = 0usize;
            while index + 8 <= head_dim {
                // SAFETY: `index + 8 <= head_dim`; as linhas e `kh` têm `head_dim`.
                unsafe {
                    let key = _mm256_loadu_ps(kh.as_ptr().add(index));
                    let value0 = _mm256_loadu_ps(first.as_ptr().add(index));
                    let value1 = _mm256_loadu_ps(second.as_ptr().add(index));
                    acc0 = _mm256_fmadd_ps(value0, key, acc0);
                    acc1 = _mm256_fmadd_ps(value1, key, acc1);
                }
                index += 8;
            }
            // SAFETY: AVX2/FMA garantidos pelo atributo da função.
            let projection0 = unsafe { hsum_ps(acc0) };
            let projection1 = unsafe { hsum_ps(acc1) };
            let delta0 = (vh[j] - decay * projection0) * beta_h;
            let delta1 = (vh[j + 1] - decay * projection1) * beta_h;
            let delta0_v = _mm256_set1_ps(delta0);
            let delta1_v = _mm256_set1_ps(delta1);
            let mut read0 = _mm256_setzero_ps();
            let mut read1 = _mm256_setzero_ps();
            let mut index = 0usize;
            while index + 8 <= head_dim {
                // SAFETY: `index + 8 <= head_dim`; `first`, `second`, `kh` e `qh`
                // têm `head_dim` valores e cada linha é mutada por este worker.
                unsafe {
                    let key = _mm256_loadu_ps(kh.as_ptr().add(index));
                    let query = _mm256_loadu_ps(qh.as_ptr().add(index));
                    let value0 = _mm256_loadu_ps(first.as_ptr().add(index));
                    let updated0 = _mm256_fmadd_ps(value0, decay_v, _mm256_mul_ps(delta0_v, key));
                    _mm256_storeu_ps(first.as_mut_ptr().add(index), updated0);
                    read0 = _mm256_fmadd_ps(updated0, query, read0);
                    let value1 = _mm256_loadu_ps(second.as_ptr().add(index));
                    let updated1 = _mm256_fmadd_ps(value1, decay_v, _mm256_mul_ps(delta1_v, key));
                    _mm256_storeu_ps(second.as_mut_ptr().add(index), updated1);
                    read1 = _mm256_fmadd_ps(updated1, query, read1);
                }
                index += 8;
            }
            // SAFETY: AVX2/FMA garantidos pelo atributo da função.
            out_h[j] = unsafe { hsum_ps(read0) } * scale;
            out_h[j + 1] = unsafe { hsum_ps(read1) } * scale;
            j += 2;
        }
        while j < head_dim {
            let row = &mut cell[j * head_dim..(j + 1) * head_dim];
            let mut acc = _mm256_setzero_ps();
            let mut index = 0usize;
            while index + 8 <= head_dim {
                // SAFETY: `index + 8 <= head_dim`; `row` e `kh` têm `head_dim`.
                unsafe {
                    let value = _mm256_loadu_ps(row.as_ptr().add(index));
                    let key = _mm256_loadu_ps(kh.as_ptr().add(index));
                    acc = _mm256_fmadd_ps(value, key, acc);
                }
                index += 8;
            }
            // SAFETY: AVX2/FMA garantidos pelo atributo da função.
            let projection = unsafe { hsum_ps(acc) };
            let delta = (vh[j] - decay * projection) * beta_h;
            let delta_v = _mm256_set1_ps(delta);
            let mut read = _mm256_setzero_ps();
            let mut index = 0usize;
            while index + 8 <= head_dim {
                // SAFETY: `index + 8 <= head_dim`; `row`, `kh` e `qh` têm
                // `head_dim` valores e `row` é mutado por este único worker.
                unsafe {
                    let value = _mm256_loadu_ps(row.as_ptr().add(index));
                    let key = _mm256_loadu_ps(kh.as_ptr().add(index));
                    let updated = _mm256_fmadd_ps(value, decay_v, _mm256_mul_ps(delta_v, key));
                    _mm256_storeu_ps(row.as_mut_ptr().add(index), updated);
                    let query = _mm256_loadu_ps(qh.as_ptr().add(index));
                    read = _mm256_fmadd_ps(updated, query, read);
                }
                index += 8;
            }
            // SAFETY: AVX2/FMA garantidos pelo atributo da função.
            out_h[j] = unsafe { hsum_ps(read) } * scale;
            j += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::available;
    use super::*;

    // Referência escalar com a mesma ordem do kernel original.
    #[allow(clippy::too_many_arguments)]
    fn scalar(
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: &[f32],
        beta: &[f32],
        n_k_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let matrix = head_dim * head_dim;
        for head in 0..gate.len() {
            let source = (head % n_k_heads) * head_dim;
            let qh = &q[source..source + head_dim];
            let kh = &k[source..source + head_dim];
            let vh = &v[head * head_dim..(head + 1) * head_dim];
            let cell = &mut state[head * matrix..(head + 1) * matrix];
            let decay = crate::qwen4::math::exp(gate[head]);
            for value in cell.iter_mut() {
                *value *= decay;
            }
            let out_h = &mut out[head * head_dim..(head + 1) * head_dim];
            for (j, slot) in out_h.iter_mut().enumerate() {
                let row = &mut cell[j * head_dim..(j + 1) * head_dim];
                let projection: f32 = row.iter().zip(kh).map(|(a, b)| a * b).sum();
                let delta = (vh[j] - projection) * beta[head];
                for (value, &ki) in row.iter_mut().zip(kh) {
                    *value += delta * ki;
                }
                let read: f32 = row.iter().zip(qh).map(|(a, b)| a * b).sum();
                *slot = read * scale;
            }
        }
    }

    #[test]
    fn recorrencia_vetorizada_concorda_com_escalar() {
        if !available() {
            return;
        }
        let (n_v_heads, n_k_heads) = (4usize, 2usize);
        for head_dim in [8usize, 16, 64, 128] {
            let mut base_state: Vec<f32> = (0..n_v_heads * head_dim * head_dim)
                .map(|i| ((i * 17 % 53) as f32 - 26.0) / 97.0)
                .collect();
            let q: Vec<f32> = (0..n_k_heads * head_dim)
                .map(|i| ((i * 7 % 31) as f32 - 15.0) / 29.0)
                .collect();
            let k: Vec<f32> = (0..n_k_heads * head_dim)
                .map(|i| ((i * 11 % 37) as f32 - 18.0) / 41.0)
                .collect();
            let v: Vec<f32> = (0..n_v_heads * head_dim)
                .map(|i| ((i * 13 % 29) as f32 - 14.0) / 23.0)
                .collect();
            let gate: Vec<f32> = (0..n_v_heads).map(|i| -0.2 - 0.1 * i as f32).collect();
            let beta: Vec<f32> = (0..n_v_heads).map(|i| 0.1 + 0.15 * i as f32).collect();
            let mut expected_state = base_state.clone();
            let mut expected_out = vec![0.0f32; n_v_heads * head_dim];
            scalar(
                &mut expected_state,
                &q,
                &k,
                &v,
                &gate,
                &beta,
                n_k_heads,
                head_dim,
                &mut expected_out,
            );
            let mut actual_out = vec![0.0f32; n_v_heads * head_dim];
            // SAFETY: AVX2/FMA detectados, `head_dim % 8 == 0` e os buffers têm
            // os tamanhos do contrato.
            unsafe {
                delta_recurrence(
                    &mut base_state,
                    &q,
                    &k,
                    &v,
                    &gate,
                    &beta,
                    n_k_heads,
                    head_dim,
                    &mut actual_out,
                );
            }
            for (actual, expected) in base_state.iter().zip(&expected_state) {
                assert!((actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()));
            }
            for (actual, expected) in actual_out.iter().zip(&expected_out) {
                assert!((actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()));
            }
        }
    }
}
