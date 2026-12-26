//! Atenção de decode agrupada por cabeça KV e dividida por faixas de posições.
//!
//! No decode (`batch = 1`) de modelos MQA/GQA, o kernel por cabeça de consulta
//! relê o mesmo KV cache `group` vezes. Aqui cada worker processa uma faixa de
//! posições para todas as cabeças do grupo, carregando cada linha de K/V uma
//! única vez; os resultados parciais (máximo, soma de exponenciais e saída)
//! são combinados depois da barreira do pool.

use std::arch::x86_64::*;

use super::super::hsum_float_8;
use super::super::math::exp_ps;
use crate::shared_ptr::SharedPtr;

/// Calcula uma faixa de posições para as `N` cabeças de um grupo KV.
///
/// # Safety
///
/// Requer AVX2/FMA; `q`, `k` e `v` cobrem as formas validadas; `scores` tem
/// `N * max_len` posições graváveis; `partial` tem `N * head_dim` posições
/// graváveis para este worker; `maxs`/`sums` têm `N` posições.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn partial_group_chunk<const N: usize>(
    q_base: *const f32,
    k_base: *const f32,
    v_base: *const f32,
    head_dim: usize,
    start: usize,
    end: usize,
    scale: f32,
    scores: *mut f32,
    max_len: usize,
    partial: *mut f32,
    maxs: *mut f32,
    sums: *mut f32,
) {
    let count = end - start;
    if count == 0 {
        // SAFETY: `maxs` e `sums` têm N posições para este worker.
        unsafe {
            for head in 0..N {
                *maxs.add(head) = f32::NEG_INFINITY;
                *sums.add(head) = 0.0;
            }
        }
        return;
    }
    // SAFETY: os ponteiros foram validados pelo chamador e `head_dim` limita
    // todos os acessos; cada faixa grava apenas as próprias posições.
    unsafe {
        // Escores: carrega cada vetor de K uma vez e atualiza as N cabeças.
        for position in start..end {
            let k = k_base.add(position * head_dim);
            let mut acc = [_mm256_setzero_ps(); N];
            let mut dim = 0usize;
            while dim + 8 <= head_dim {
                let kv = _mm256_loadu_ps(k.add(dim));
                for (head, slot) in acc.iter_mut().enumerate() {
                    let q = _mm256_loadu_ps(q_base.add(head * head_dim + dim));
                    *slot = _mm256_fmadd_ps(q, kv, *slot);
                }
                dim += 8;
            }
            let offset = position - start;
            for (head, slot) in acc.iter().enumerate() {
                let mut dot = hsum_float_8(*slot);
                let mut tail = dim;
                while tail < head_dim {
                    dot += *q_base.add(head * head_dim + tail) * *k.add(tail);
                    tail += 1;
                }
                *scores.add(head * max_len + offset) = dot * scale;
            }
        }

        // Exponentiais locais ao chunk, guardando o máximo e a soma do chunk.
        for head in 0..N {
            let row = scores.add(head * max_len);
            let mut max_score = f32::NEG_INFINITY;
            for offset in 0..count {
                let score = *row.add(offset);
                if score > max_score {
                    max_score = score;
                }
            }
            let max_vector = _mm256_set1_ps(max_score);
            let mut sum_vector = _mm256_setzero_ps();
            let mut offset = 0usize;
            while offset + 8 <= count {
                let shifted = _mm256_sub_ps(_mm256_loadu_ps(row.add(offset)), max_vector);
                let exponent = exp_ps(shifted);
                _mm256_storeu_ps(row.add(offset), exponent);
                sum_vector = _mm256_add_ps(sum_vector, exponent);
                offset += 8;
            }
            let mut sum = hsum_float_8(sum_vector);
            while offset < count {
                let exponent = (*row.add(offset) - max_score).exp();
                *row.add(offset) = exponent;
                sum += exponent;
                offset += 1;
            }
            *maxs.add(head) = max_score;
            *sums.add(head) = sum;
        }

        // Soma ponderada de V: cada vetor de V é carregado uma vez por bloco.
        let mut dim = 0usize;
        while dim + 8 <= head_dim {
            let mut acc = [_mm256_setzero_ps(); N];
            for offset in 0..count {
                let value = _mm256_loadu_ps(v_base.add((start + offset) * head_dim + dim));
                for (head, slot) in acc.iter_mut().enumerate() {
                    let weight = _mm256_set1_ps(*scores.add(head * max_len + offset));
                    *slot = _mm256_fmadd_ps(weight, value, *slot);
                }
            }
            for (head, slot) in acc.iter().enumerate() {
                _mm256_storeu_ps(partial.add(head * head_dim + dim), *slot);
            }
            dim += 8;
        }
        while dim < head_dim {
            let mut acc = [0.0f32; N];
            for offset in 0..count {
                let value = *v_base.add((start + offset) * head_dim + dim);
                for (head, slot) in acc.iter_mut().enumerate() {
                    *slot += *scores.add(head * max_len + offset) * value;
                }
            }
            for (head, slot) in acc.iter().enumerate() {
                *partial.add(head * head_dim + dim) = *slot;
            }
            dim += 1;
        }
    }
}

/// Despacha um worker para o grupo `N`, iterando as cabeças KV.
///
/// # Safety
///
/// As mesmas precondições de [`partial_group_chunk`]; as regiões recebidas
/// pertencem exclusivamente ao worker.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn worker_chunk<const N: usize>(
    worker: usize,
    threads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    first: usize,
    start: usize,
    end: usize,
    max_len: usize,
    scale: f32,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    scores: *mut f32,
    partials: &SharedPtr<f32>,
    maxs: &SharedPtr<f32>,
    sums: &SharedPtr<f32>,
) {
    let partial_stride = N * head_dim;
    // SAFETY: cada `slot` é exclusivo deste worker e cobre as formas validadas.
    unsafe {
        for kv_head in 0..n_kv {
            let head_base = kv_head * N;
            let q_base = query.as_ptr().add(head_base * head_dim);
            let k_base = keys.as_ptr().add((kv_head * capacity + first) * head_dim);
            let v_base = values.as_ptr().add((kv_head * capacity + first) * head_dim);
            let slot = kv_head * threads + worker;
            let partial = partials.slice_mut(slot * partial_stride, partial_stride);
            let max_slice = maxs.slice_mut(slot * N, N);
            let sum_slice = sums.slice_mut(slot * N, N);
            partial_group_chunk::<N>(
                q_base,
                k_base,
                v_base,
                head_dim,
                start,
                end,
                scale,
                scores,
                max_len,
                partial.as_mut_ptr(),
                max_slice.as_mut_ptr(),
                sum_slice.as_mut_ptr(),
            );
        }
    }
}

/// Combina os parciais dos workers em uma cabeça KV e grava a saída final.
///
/// # Safety
///
/// Requer AVX2/FMA; `partials` contém `active * N * head_dim` valores para
/// esta cabeça KV, com `maxs`/`sums` por worker; `out` tem `N * head_dim`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn combine_group(
    partials: *const f32,
    maxs: *const f32,
    sums: *const f32,
    head_dim: usize,
    n: usize,
    active: usize,
    out: *mut f32,
) {
    let partial_stride = n * head_dim;
    let mut scales = vec![0.0f32; active];
    // SAFETY: todos os acessos ficam dentro dos buffers do chamador.
    unsafe {
        for head in 0..n {
            let mut global_max = f32::NEG_INFINITY;
            for worker in 0..active {
                let m = *maxs.add(worker * n + head);
                if m > global_max {
                    global_max = m;
                }
            }
            let mut global_sum = 0.0f32;
            for (worker, scale) in scales.iter_mut().enumerate() {
                let m = *maxs.add(worker * n + head);
                let weight = (m - global_max).exp();
                *scale = weight;
                global_sum += weight * *sums.add(worker * n + head);
            }
            let inv_sum = 1.0 / global_sum;
            let out_head = out.add(head * head_dim);
            let mut dim = 0usize;
            while dim + 8 <= head_dim {
                let mut acc = _mm256_setzero_ps();
                for (worker, &scale) in scales.iter().enumerate() {
                    let weight = _mm256_set1_ps(scale);
                    let value = _mm256_loadu_ps(
                        partials.add(worker * partial_stride + head * head_dim + dim),
                    );
                    acc = _mm256_fmadd_ps(weight, value, acc);
                }
                acc = _mm256_mul_ps(acc, _mm256_set1_ps(inv_sum));
                _mm256_storeu_ps(out_head.add(dim), acc);
                dim += 8;
            }
            while dim < head_dim {
                let mut sum = 0.0f32;
                for (worker, &scale) in scales.iter().enumerate() {
                    sum += scale * *partials.add(worker * partial_stride + head * head_dim + dim);
                }
                *out_head.add(dim) = sum * inv_sum;
                dim += 1;
            }
        }
    }
}

/// Executa atenção agrupada de um token distribuindo posições no pool.
///
/// # Safety
///
/// Requer AVX2/FMA; `query`, `keys`, `values` e `output` cobrem as formas
/// declaradas; `n_heads = n_kv * N` com `N` em `{2, 4, 8}`; `count > 0`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn attention_split_pool_f32(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    output: &mut [f32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    first: usize,
    count: usize,
    scale: f32,
    pool: &crate::pool::SpinPool,
) {
    let threads = pool.threads();
    let group = n_heads / n_kv;
    let max_len = count.div_ceil(threads.max(1)).max(1);
    let base = count / threads.max(1);
    let remainder = count % threads.max(1);
    let partial_stride = threads * n_kv * group * head_dim;
    let stat_stride = threads * n_kv * group;
    let score_stride = group * max_len;
    let mut scores = vec![0.0f32; threads * score_stride];
    let mut partials = vec![0.0f32; partial_stride];
    let mut maxs = vec![0.0f32; stat_stride];
    let mut sums = vec![0.0f32; stat_stride];
    let scores_ptr = SharedPtr::new(scores.as_mut_ptr());
    let partials_ptr = SharedPtr::new(partials.as_mut_ptr());
    let maxs_ptr = SharedPtr::new(maxs.as_mut_ptr());
    let sums_ptr = SharedPtr::new(sums.as_mut_ptr());
    pool.execute(|worker| {
        let start = worker * base + worker.min(remainder);
        let end = start + base + usize::from(worker < remainder);
        // SAFETY: a faixa de escores pertence apenas a este worker.
        let scores_pointer =
            unsafe { scores_ptr.slice_mut(worker * score_stride, score_stride) }.as_mut_ptr();
        // SAFETY: `group` casa com `n_heads/n_kv`; cada worker recebe faixas
        // disjuntas e o pool sincroniza a escrita antes da combinação.
        unsafe {
            match group {
                2 => worker_chunk::<2>(
                    worker,
                    threads,
                    n_kv,
                    head_dim,
                    capacity,
                    first,
                    start,
                    end,
                    max_len,
                    scale,
                    query,
                    keys,
                    values,
                    scores_pointer,
                    &partials_ptr,
                    &maxs_ptr,
                    &sums_ptr,
                ),
                4 => worker_chunk::<4>(
                    worker,
                    threads,
                    n_kv,
                    head_dim,
                    capacity,
                    first,
                    start,
                    end,
                    max_len,
                    scale,
                    query,
                    keys,
                    values,
                    scores_pointer,
                    &partials_ptr,
                    &maxs_ptr,
                    &sums_ptr,
                ),
                _ => worker_chunk::<8>(
                    worker,
                    threads,
                    n_kv,
                    head_dim,
                    capacity,
                    first,
                    start,
                    end,
                    max_len,
                    scale,
                    query,
                    keys,
                    values,
                    scores_pointer,
                    &partials_ptr,
                    &maxs_ptr,
                    &sums_ptr,
                ),
            }
        }
    });
    let out_ptr = output.as_mut_ptr();
    // SAFETY: `pool.execute` sincronizou os parciais; cada cabeça KV combina
    // os parciais dos `threads` workers e grava sua saída disjunta.
    unsafe {
        for kv_head in 0..n_kv {
            let partials_base = partials.as_ptr().add(kv_head * threads * group * head_dim);
            let maxs_base = maxs.as_ptr().add(kv_head * threads * group);
            let sums_base = sums.as_ptr().add(kv_head * threads * group);
            combine_group(
                partials_base,
                maxs_base,
                sums_base,
                head_dim,
                group,
                threads,
                out_ptr.add(kv_head * group * head_dim),
            );
        }
    }
}
