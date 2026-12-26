//! Atenção agrupada por cabeça KV (GQA/MQA) em AVX2/FMA para o prefill.
//!
//! Quando `group = n_heads / n_kv` é 2, 4 ou 8, uma tarefa processa todas as
//! cabeças de consulta ligadas à mesma cabeça KV. Cada linha de `keys` e
//! `values` é carregada uma única vez e reutilizada pelas `N` cabeças, o que
//! reduz o tráfego de memória do KV cache por um fator `N`. O decode (lote 1)
//! continua no kernel por cabeça, que expõe mais tarefas ao pool.

use std::arch::x86_64::*;

use super::super::hsum_float_8;
use super::head::softmax;
use crate::shared_ptr::SharedPtr;

/// Indica se o grupo de cabeças tem uma instância vetorizada agrupada.
pub(super) fn supported(group: usize) -> bool {
    matches!(group, 2 | 4 | 8)
}

/// Calcula as `N` cabeças de consulta de um token ligadas a uma cabeça KV.
///
/// `task = token * n_kv + cabeça KV`; o bloco de saída é contíguo
/// (`N * head_dim`) e os escores usam `N` faixas de `count` valores.
///
/// # Safety
///
/// Requer AVX2/FMA; `q_ptr`, `k_ptr`, `v_ptr` e `out` cobrem as formas
/// validadas; `scores` tem `N * (start_position + token + 1)` posições
/// graváveis e `out` é exclusivo desta tarefa.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn compute_group_task<const N: usize>(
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
    debug_assert_eq!(n_heads, n_kv * N);
    let token = task / n_kv;
    let kv_head = task % n_kv;
    let seq_len = start_position + token + 1;
    let first = window.map_or(0, |limit| seq_len.saturating_sub(limit));
    let count = seq_len - first;
    let head_base = kv_head * N;
    let q_offset = (token * n_heads + head_base) * head_dim;
    let out_offset = q_offset;
    let kv_offset = (kv_head * capacity + first) * head_dim;

    // SAFETY: `out` pertence apenas a esta tarefa; o bloco de N cabeças é
    // contíguo e `q_ptr`/`k_ptr`/`v_ptr` cobrem as formas do contrato.
    unsafe {
        let out_base = out.slice_mut(out_offset, N * head_dim).as_mut_ptr();
        let q_base = q_ptr.add(q_offset);
        let k_base = k_ptr.add(kv_offset);
        let v_base = v_ptr.add(kv_offset);
        let q_heads: [*const f32; N] = std::array::from_fn(|h| q_base.add(h * head_dim));
        let out_heads: [*mut f32; N] = std::array::from_fn(|h| out_base.add(h * head_dim));

        // Escores: para cada posição, carrega a chave uma vez e atualiza as N
        // cabeças; cada cabeça mantém seu acumulador em um registrador YMM.
        for position in 0..count {
            let k = k_base.add(position * head_dim);
            let mut acc = [_mm256_setzero_ps(); N];
            let mut dim = 0usize;
            while dim + 8 <= head_dim {
                let kv = _mm256_loadu_ps(k.add(dim));
                for head in 0..N {
                    let q = _mm256_loadu_ps(q_heads[head].add(dim));
                    acc[head] = _mm256_fmadd_ps(q, kv, acc[head]);
                }
                dim += 8;
            }
            for head in 0..N {
                let mut dot = hsum_float_8(acc[head]);
                let mut tail = dim;
                while tail < head_dim {
                    dot += *q_heads[head].add(tail) * *k.add(tail);
                    tail += 1;
                }
                *scores.add(head * count + position) = dot * scale;
            }
        }

        for head in 0..N {
            softmax(scores.add(head * count), count);
        }

        // Soma ponderada de `values`: cada vetor de 8 dimensões é carregado uma
        // vez por posição e multiplicado pelos N pesos das cabeças.
        let mut dim = 0usize;
        while dim + 8 <= head_dim {
            let mut acc = [_mm256_setzero_ps(); N];
            for position in 0..count {
                let values = _mm256_loadu_ps(v_base.add(position * head_dim + dim));
                for (head, acc_head) in acc.iter_mut().enumerate() {
                    let weight = _mm256_set1_ps(*scores.add(head * count + position));
                    *acc_head = _mm256_fmadd_ps(weight, values, *acc_head);
                }
            }
            for (head, acc_head) in acc.iter().enumerate() {
                _mm256_storeu_ps(out_heads[head].add(dim), *acc_head);
            }
            dim += 8;
        }
        while dim < head_dim {
            let mut acc = [0.0f32; N];
            for position in 0..count {
                let value = *v_base.add(position * head_dim + dim);
                for (head, acc_head) in acc.iter_mut().enumerate() {
                    *acc_head += *scores.add(head * count + position) * value;
                }
            }
            for (head, acc_head) in acc.iter().enumerate() {
                *out_heads[head].add(dim) = *acc_head;
            }
            dim += 1;
        }
    }
}

/// Atalho para despachar a instância `N` correspondente ao grupo.
///
/// # Safety
///
/// As mesmas precondições de [`compute_group_task`].
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dispatch_group_task(
    group: usize,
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
    // SAFETY: o chamador garante as precondições e `group` foi validado por
    // [`supported`].
    unsafe {
        match group {
            2 => compute_group_task::<2>(
                task,
                q_ptr,
                k_ptr,
                v_ptr,
                out,
                n_heads,
                n_kv,
                head_dim,
                capacity,
                start_position,
                window,
                scale,
                scores,
            ),
            4 => compute_group_task::<4>(
                task,
                q_ptr,
                k_ptr,
                v_ptr,
                out,
                n_heads,
                n_kv,
                head_dim,
                capacity,
                start_position,
                window,
                scale,
                scores,
            ),
            8 => compute_group_task::<8>(
                task,
                q_ptr,
                k_ptr,
                v_ptr,
                out,
                n_heads,
                n_kv,
                head_dim,
                capacity,
                start_position,
                window,
                scale,
                scores,
            ),
            _ => unreachable!("grupo validado por supported"),
        }
    }
}
