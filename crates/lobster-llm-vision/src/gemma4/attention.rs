//! Atenção visual bidirecional do ViT Gemma 4.
//!
//! `q`, `k`, `v` e `out` têm layout `[tokens, heads * dim]`. O caminho escalar
//! é a referência; em `x86_64` com AVX2+FMA o produto escalar e a soma
//! ponderada usam SIMD, escolhidos em tempo de execução. As linhas são
//! divididas entre as threads pelo pool do chamador.

use lobster_core_cpu::ThreadPool;

use crate::VisionError;

use super::parallel::for_each_rows;

/// Calcula a atenção bidirecional com escala 1 e grava em `out`.
///
/// Retorna erro se as dimensões forem incompatíveis ou a quantidade de
/// elementos exceder o tamanho representável.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    width: usize,
    heads: usize,
    out: &mut [f32],
    pool: Option<&ThreadPool>,
) -> Result<(), VisionError> {
    if heads == 0 || width == 0 || width % heads != 0 || tokens == 0 {
        return Err(VisionError::Invalid(
            "atenção visual com dimensões inválidas".into(),
        ));
    }
    let expected = tokens.checked_mul(width).ok_or_else(|| {
        VisionError::Invalid("atenção visual excede o tamanho representável".into())
    })?;
    if q.len() != expected || k.len() != expected || v.len() != expected || out.len() != expected {
        return Err(VisionError::Invalid(
            "atenção visual com formas incompatíveis".into(),
        ));
    }
    let dim = width / heads;
    #[cfg(target_arch = "x86_64")]
    let simd = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    for_each_rows(pool, tokens, width, out, |range, dst| {
        let mut scores = vec![0.0_f32; tokens];
        for (local, dest_row) in dst.chunks_exact_mut(width).enumerate() {
            let token = range.start + local;
            let q_row = &q[token * width..(token + 1) * width];
            #[cfg(target_arch = "x86_64")]
            if simd {
                // SAFETY: a checagem em tempo de execução garante AVX2 e FMA;
                // as fatias e índices já foram validados acima.
                unsafe {
                    attend_row_avx2(q_row, k, v, width, dim, heads, dest_row, &mut scores);
                }
                continue;
            }
            let _ = simd;
            attend_row_scalar(q_row, k, v, width, dim, heads, dest_row, &mut scores);
        }
    });
    Ok(())
}

// Implementação escalar de referência para uma linha (um token) da atenção.
#[allow(clippy::too_many_arguments)]
fn attend_row_scalar(
    q_row: &[f32],
    k: &[f32],
    v: &[f32],
    width: usize,
    dim: usize,
    heads: usize,
    out: &mut [f32],
    scores: &mut [f32],
) {
    for head in 0..heads {
        let offset = head * dim;
        let query = &q_row[offset..offset + dim];
        for (t, score) in scores.iter_mut().enumerate() {
            let key = &k[t * width + offset..t * width + offset + dim];
            *score = query.iter().zip(key).map(|(a, b)| a * b).sum();
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for score in scores.iter_mut() {
            *score = (*score - max).exp();
            sum += *score;
        }
        for score in scores.iter_mut() {
            *score /= sum;
        }
        let dest = &mut out[offset..offset + dim];
        dest.fill(0.0);
        for (t, &weight) in scores.iter().enumerate() {
            let value = &v[t * width + offset..t * width + offset + dim];
            for (d, x) in dest.iter_mut().zip(value) {
                *d += weight * x;
            }
        }
    }
}

// Caminho AVX2+FMA de uma linha; mesma ordem numérica do caminho escalar por
// cabeça, com soma horizontal dos produtos e acumulação por bloco de 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_row_avx2(
    q_row: &[f32],
    k: &[f32],
    v: &[f32],
    width: usize,
    dim: usize,
    heads: usize,
    out: &mut [f32],
    scores: &mut [f32],
) {
    use std::arch::x86_64::*;
    // SAFETY: o chamador comprova AVX2+FMA e valida que todas as fatias têm
    // `tokens * width` elementos; os acessos usam cargas/escritas não
    // alinhadas dentro desses limites.
    unsafe {
        for head in 0..heads {
            let offset = head * dim;
            let query = q_row.as_ptr().add(offset);
            for (t, score) in scores.iter_mut().enumerate() {
                let key = k.as_ptr().add(t * width + offset);
                let mut acc = _mm256_setzero_ps();
                let mut i = 0usize;
                while i + 8 <= dim {
                    let a = _mm256_loadu_ps(query.add(i));
                    let b = _mm256_loadu_ps(key.add(i));
                    acc = _mm256_fmadd_ps(a, b, acc);
                    i += 8;
                }
                // Soma horizontal de `acc` em F32.
                let lo = _mm256_castps256_ps128(acc);
                let hi = _mm256_extractf128_ps(acc, 1);
                let sum4 = _mm_add_ps(lo, hi);
                let shuf = _mm_movehdup_ps(sum4);
                let sums = _mm_add_ps(sum4, shuf);
                let shuf2 = _mm_movehl_ps(shuf, sums);
                let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
                while i < dim {
                    total += *query.add(i) * *key.add(i);
                    i += 1;
                }
                *score = total;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for score in scores.iter_mut() {
                *score = (*score - max).exp();
                sum += *score;
            }
            for score in scores.iter_mut() {
                *score /= sum;
            }
            let dest = out.as_mut_ptr().add(offset);
            let mut j = 0usize;
            while j + 8 <= dim {
                let mut acc = _mm256_setzero_ps();
                for (t, &weight) in scores.iter().enumerate() {
                    let w = _mm256_set1_ps(weight);
                    let value = _mm256_loadu_ps(v.as_ptr().add(t * width + offset + j));
                    acc = _mm256_fmadd_ps(w, value, acc);
                }
                _mm256_storeu_ps(dest.add(j), acc);
                j += 8;
            }
            while j < dim {
                let mut value = 0.0_f32;
                for (t, &weight) in scores.iter().enumerate() {
                    value += weight * *v.as_ptr().add(t * width + offset + j);
                }
                *dest.add(j) = value;
                j += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Valores pseudoaleatórios determinísticos em [-1, 1).
    fn values(seed: u64, count: usize) -> Vec<f32> {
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

    // Referência escalar linha a linha, sem paralelismo.
    fn scalar_reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        tokens: usize,
        width: usize,
        heads: usize,
    ) -> Vec<f32> {
        let dim = width / heads;
        let mut out = vec![0.0_f32; tokens * width];
        let mut scores = vec![0.0_f32; tokens];
        for token in 0..tokens {
            let row = &q[token * width..(token + 1) * width];
            let dest = &mut out[token * width..(token + 1) * width];
            attend_row_scalar(row, k, v, width, dim, heads, dest, &mut scores);
        }
        out
    }

    // Compara com tolerância relativa e absoluta conjuntas.
    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            let limit = tolerance * (1.0 + e.abs());
            assert!((a - e).abs() <= limit, "índice {i}: {a} vs {e}");
        }
    }

    // SIMD e pool precisam bater com a referência escalar e ser determinísticos.
    #[test]
    fn atencao_simd_e_paralela_batem_com_escalar() {
        let (tokens, heads, dim) = (37, 3, 64);
        let width = heads * dim;
        let q = values(11, tokens * width);
        let k = values(23, tokens * width);
        let v = values(37, tokens * width);
        let expected = scalar_reference(&q, &k, &v, tokens, width, heads);

        let mut single = vec![0.0_f32; tokens * width];
        attention(&q, &k, &v, tokens, width, heads, &mut single, None).expect("single");
        assert_close(&single, &expected, 1e-4);

        let pool = ThreadPool::new(4).expect("pool");
        let mut parallel = vec![0.0_f32; tokens * width];
        attention(&q, &k, &v, tokens, width, heads, &mut parallel, Some(&pool)).expect("paralela");
        assert_close(&parallel, &expected, 1e-4);

        let mut again = vec![0.0_f32; tokens * width];
        attention(&q, &k, &v, tokens, width, heads, &mut again, Some(&pool)).expect("repetição");
        assert_eq!(parallel, again, "resultado precisa ser determinístico");
    }

    // Dimensões inválidas retornam erro sem panic.
    #[test]
    fn atencao_rejeita_dimensoes_invalidas() {
        let mut out = vec![0.0_f32; 4];
        assert!(attention(&[0.0; 4], &[0.0; 4], &[0.0; 4], 2, 2, 3, &mut out, None).is_err());
        let mut short = vec![0.0_f32; 3];
        assert!(attention(&[0.0; 4], &[0.0; 4], &[0.0; 4], 2, 2, 1, &mut short, None).is_err());
        assert!(attention(&[], &[], &[], 0, 2, 1, &mut [], None).is_err());
    }
}
