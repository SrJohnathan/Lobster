//! Kernel de uma cabeça de atenção: produto escalar, softmax e soma de `values`.
//!
//! O layout segue o contrato do backend: `query`/`output` em `[lote, n_heads,
//! head_dim]` e `keys`/`values` em `[n_kv, capacity, head_dim]`. Cada cabeça
//! calcula os escores com produto escalar vetorizado, aplica softmax com
//! `exp` vetorizado e acumula `values` em blocos de 32 dimensões.

use std::arch::x86_64::*;

use super::super::hsum_float_8;
use super::super::math::exp_ps;
use crate::shared_ptr::SharedPtr;

/// Produto escalar `q · k` com `head_dim` valores, usando dois acumuladores.
///
/// # Safety
///
/// Requer CPU com AVX2/FMA e que `q` e `k` tenham `head_dim` valores legíveis.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot(q: *const f32, k: *const f32, head_dim: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut dim = 0usize;
    // SAFETY: os laços só acessam `0..head_dim` de ambos os ponteiros.
    unsafe {
        while dim + 16 <= head_dim {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(q.add(dim)),
                _mm256_loadu_ps(k.add(dim)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(q.add(dim + 8)),
                _mm256_loadu_ps(k.add(dim + 8)),
                acc1,
            );
            dim += 16;
        }
        while dim + 8 <= head_dim {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(q.add(dim)),
                _mm256_loadu_ps(k.add(dim)),
                acc0,
            );
            dim += 8;
        }
        let mut sum = hsum_float_8(_mm256_add_ps(acc0, acc1));
        while dim < head_dim {
            sum += *q.add(dim) * *k.add(dim);
            dim += 1;
        }
        sum
    }
}

/// Softmax no lugar sobre `scores[0..seq_len]`.
///
/// Subtrai o máximo, aplica `exp` vetorizado e normaliza pela soma. A cauda
/// menor que oito usa `f32::exp`.
///
/// # Safety
///
/// Requer CPU com AVX2/FMA e `scores` legível e gravável em `0..seq_len`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn softmax(scores: *mut f32, seq_len: usize) {
    // SAFETY: todas as leituras e escritas ficam em `0..seq_len`.
    unsafe {
        let mut max_score = f32::NEG_INFINITY;
        for position in 0..seq_len {
            let score = *scores.add(position);
            if score > max_score {
                max_score = score;
            }
        }
        let max_vector = _mm256_set1_ps(max_score);
        let mut sum_vector = _mm256_setzero_ps();
        let mut position = 0usize;
        while position + 8 <= seq_len {
            let shifted = _mm256_sub_ps(_mm256_loadu_ps(scores.add(position)), max_vector);
            let exponent = exp_ps(shifted);
            _mm256_storeu_ps(scores.add(position), exponent);
            sum_vector = _mm256_add_ps(sum_vector, exponent);
            position += 8;
        }
        let mut sum = hsum_float_8(sum_vector);
        while position < seq_len {
            let exponent = (*scores.add(position) - max_score).exp();
            *scores.add(position) = exponent;
            sum += exponent;
            position += 1;
        }
        let inverse = 1.0 / sum;
        let inverse_vector = _mm256_set1_ps(inverse);
        position = 0;
        while position + 8 <= seq_len {
            let values = _mm256_mul_ps(_mm256_loadu_ps(scores.add(position)), inverse_vector);
            _mm256_storeu_ps(scores.add(position), values);
            position += 8;
        }
        while position < seq_len {
            *scores.add(position) *= inverse;
            position += 1;
        }
    }
}

/// Calcula uma cabeça: escores, softmax e soma ponderada de `values`.
///
/// # Safety
///
/// Requer CPU com AVX2/FMA; `q`, `k_head`, `v_head` e `out` têm `head_dim`
/// valores (os dois do KV cobrem `seq_len * head_dim`); `scores` tem
/// `seq_len` posições graváveis.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn head(
    q: *const f32,
    k_head: *const f32,
    v_head: *const f32,
    head_dim: usize,
    seq_len: usize,
    scale: f32,
    scores: *mut f32,
    out: *mut f32,
) {
    // SAFETY: os limites são responsabilidade do chamador, conforme o contrato.
    unsafe {
        for position in 0..seq_len {
            let score = dot(q, k_head.add(position * head_dim), head_dim) * scale;
            *scores.add(position) = score;
        }
        softmax(scores, seq_len);

        // Acumula 32 dimensões por vez para reutilizar cada peso em 4 vetores.
        let mut dim = 0usize;
        while dim + 32 <= head_dim {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            for position in 0..seq_len {
                let weight = _mm256_set1_ps(*scores.add(position));
                let row = v_head.add(position * head_dim + dim);
                acc0 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(row), acc0);
                acc1 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(row.add(8)), acc1);
                acc2 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(row.add(16)), acc2);
                acc3 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(row.add(24)), acc3);
            }
            _mm256_storeu_ps(out.add(dim), acc0);
            _mm256_storeu_ps(out.add(dim + 8), acc1);
            _mm256_storeu_ps(out.add(dim + 16), acc2);
            _mm256_storeu_ps(out.add(dim + 24), acc3);
            dim += 32;
        }
        while dim + 8 <= head_dim {
            let mut acc = _mm256_setzero_ps();
            for position in 0..seq_len {
                let weight = _mm256_set1_ps(*scores.add(position));
                acc = _mm256_fmadd_ps(
                    weight,
                    _mm256_loadu_ps(v_head.add(position * head_dim + dim)),
                    acc,
                );
            }
            _mm256_storeu_ps(out.add(dim), acc);
            dim += 8;
        }
        while dim < head_dim {
            let mut acc = 0.0f32;
            for position in 0..seq_len {
                acc += *scores.add(position) * *v_head.add(position * head_dim + dim);
            }
            *out.add(dim) = acc;
            dim += 1;
        }
    }
}

/// Calcula a tarefa `task = token * n_heads + cabeça` sobre o KV cache.
///
/// # Safety
///
/// Requer AVX2/FMA; os ponteiros cobrem as formas validadas; `scores` tem
/// `start_position + token + 1` posições graváveis e `out` é exclusivo da tarefa.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn compute_task(
    task: usize,
    q_ptr: *const f32,
    k_ptr: *const f32,
    v_ptr: *const f32,
    out: &SharedPtr<f32>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    start_position: usize,
    window: Option<usize>,
    scale: f32,
    scores: *mut f32,
) {
    let token = task / n_heads;
    let head_index = task % n_heads;
    let group = n_heads / n_kv;
    let seq_len = start_position + token + 1;
    // A janela limita a atenção às posições `first..seq_len` mais recentes.
    let first = window.map_or(0, |limit| seq_len.saturating_sub(limit));
    let count = seq_len - first;
    let offset = (token * n_heads + head_index) * head_dim;
    let kv_base = ((head_index / group) * capacity + first) * head_dim;
    // SAFETY: `out` pertence apenas a esta tarefa; as cabeças KV (deslocadas
    // por `first`) e a query estão dentro dos buffers garantidos pelo chamador.
    unsafe {
        let out_slice = out.slice_mut(offset, head_dim);
        head(
            q_ptr.add(offset),
            k_ptr.add(kv_base),
            v_ptr.add(kv_base),
            head_dim,
            count,
            scale,
            scores,
            out_slice.as_mut_ptr(),
        );
    }
}
