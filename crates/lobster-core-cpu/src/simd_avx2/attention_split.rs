//! Atenção de decode agrupada por cabeça KV e dividida por faixas de posições.
//!
//! No decode (`batch = 1`) de modelos MQA/GQA, o kernel por cabeça de consulta
//! relê o mesmo KV cache `group` vezes. Aqui cada worker processa uma faixa de
//! posições para todas as cabeças do grupo, carregando cada linha de K/V uma
//! única vez; os resultados parciais (máximo, soma de exponenciais e saída)
//! são combinados depois da barreira do pool.

use std::arch::x86_64::*;

use crate::shared_ptr::SharedPtr;

#[path = "attention_split_workers.rs"]
mod attention_split_workers;

use attention_split_workers::worker_chunk;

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
