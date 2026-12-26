//! Atenção GQA/MQA (query única ou em lote) em AVX2/FMA.
//!
//! Este módulo distribui tarefas `(token, cabeça)` em série ou no pool; o
//! kernel de uma cabeça fica em `attention_head.rs`.

#[path = "attention_group.rs"]
mod group;
#[path = "attention_head.rs"]
mod head;
#[path = "attention_split.rs"]
mod split;

use group::{dispatch_group_task, supported as grouped_supported};
use head::compute_task;

use crate::pool::SpinPool;
use crate::shared_ptr::SharedPtr;

/// Atenção causal em lote `[lote, n_heads, head_dim]` sobre o KV cache.
///
/// O token `t` atende às posições `0..start_position + t + 1`, limitadas às
/// `window` mais recentes quando informada. Requer `n_heads` múltiplo de
/// `n_kv` e dimensões já validadas pelo backend.
///
/// # Safety
///
/// Requer CPU com AVX2/FMA e que os slices cubram as formas declaradas.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn attention_batch_f32(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    output: &mut [f32],
    batch: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    start_position: usize,
    window: Option<usize>,
    scale: f32,
) {
    let tasks = batch * n_heads;
    let out = SharedPtr::new(output.as_mut_ptr());
    let (q_ptr, k_ptr, v_ptr) = (query.as_ptr(), keys.as_ptr(), values.as_ptr());
    let group = n_heads / n_kv;
    if grouped_supported(group) {
        let max_len = start_position + batch;
        let mut scratch = vec![0.0f32; group * max_len];
        let score_ptr = scratch.as_mut_ptr();
        let tasks = batch * n_kv;
        // SAFETY: as tarefas cobrem todos os tokens e cabeças KV, cada uma
        // escreve apenas na própria saída e reutiliza os escores em sequência.
        unsafe {
            for task in 0..tasks {
                dispatch_group_task(
                    group,
                    task,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    &out,
                    n_heads,
                    n_kv,
                    head_dim,
                    capacity,
                    start_position,
                    window,
                    scale,
                    score_ptr,
                );
            }
        }
        return;
    }
    let mut scores = vec![0.0f32; start_position + batch];
    let score_ptr = scores.as_mut_ptr();
    // SAFETY: as tarefas são executadas em sequência e cobrem todas as
    // cabeças de todos os tokens, com escrita disjunta na saída.
    unsafe {
        for task in 0..tasks {
            compute_task(
                task,
                q_ptr,
                k_ptr,
                v_ptr,
                &out,
                n_heads,
                n_kv,
                head_dim,
                capacity,
                start_position,
                window,
                scale,
                score_ptr,
            );
        }
    }
}

/// Versão paralela da atenção em lote: distribui tarefas `(token, cabeça)`
/// no pool, com um buffer de escores por worker.
///
/// # Safety
///
/// Requer CPU com AVX2/FMA e que os slices cubram as formas declaradas.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn attention_batch_pool_f32(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    output: &mut [f32],
    batch: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    start_position: usize,
    window: Option<usize>,
    scale: f32,
    pool: &SpinPool,
) {
    let max_len = start_position + batch;
    let group = n_heads / n_kv;
    let grouped_tasks = batch * n_kv;
    let threads = pool.threads();
    if batch == 1 && grouped_supported(group) && threads > 1 {
        let seq_len = start_position + 1;
        let first = window.map_or(0, |limit| seq_len.saturating_sub(limit));
        let count = seq_len - first;
        if count >= threads {
            // SAFETY: AVX2/FMA confirmados pelo chamador; `group` é suportado e
            // os slices cobrem as formas validadas.
            unsafe {
                split::attention_split_pool_f32(
                    query, keys, values, output, n_heads, n_kv, head_dim, capacity, first, count,
                    scale, pool,
                );
            }
            return;
        }
    }
    if batch >= 2 && grouped_supported(group) && grouped_tasks >= threads {
        let worker_len = group * max_len;
        let mut scratch = vec![0.0f32; threads * worker_len];
        let scores = SharedPtr::new(scratch.as_mut_ptr());
        let out = SharedPtr::new(output.as_mut_ptr());
        pool.execute(|worker| {
            let chunk = grouped_tasks.div_ceil(threads);
            let start = (worker * chunk).min(grouped_tasks);
            let end = ((worker + 1) * chunk).min(grouped_tasks);
            // SAFETY: cada worker usa apenas sua faixa de escores e escreve nas
            // saídas das suas tarefas; `pool.execute` sincroniza a memória.
            unsafe {
                let worker_scores = scores
                    .slice_mut(worker * worker_len, worker_len)
                    .as_mut_ptr();
                for task in start..end {
                    dispatch_group_task(
                        group,
                        task,
                        query.as_ptr(),
                        keys.as_ptr(),
                        values.as_ptr(),
                        &out,
                        n_heads,
                        n_kv,
                        head_dim,
                        capacity,
                        start_position,
                        window,
                        scale,
                        worker_scores,
                    );
                }
            }
        });
        return;
    }
    let tasks = batch * n_heads;
    let mut scratch = vec![0.0f32; threads * max_len];
    let scores = SharedPtr::new(scratch.as_mut_ptr());
    let out = SharedPtr::new(output.as_mut_ptr());
    pool.execute(|worker| {
        let chunk = tasks.div_ceil(threads);
        let start = (worker * chunk).min(tasks);
        let end = ((worker + 1) * chunk).min(tasks);
        // SAFETY: cada worker usa apenas sua faixa de escores e escreve nas
        // saídas das suas tarefas; `pool.execute` garante memória sincronizada.
        unsafe {
            let worker_scores = scores.slice_mut(worker * max_len, max_len).as_mut_ptr();
            for task in start..end {
                compute_task(
                    task,
                    query.as_ptr(),
                    keys.as_ptr(),
                    values.as_ptr(),
                    &out,
                    n_heads,
                    n_kv,
                    head_dim,
                    capacity,
                    start_position,
                    window,
                    scale,
                    worker_scores,
                );
            }
        }
    });
}

/// Atenção com query única sobre um KV cache preenchido (`seq_len` posições).
///
/// # Safety
///
/// Requer CPU com AVX2/FMA e que os slices cubram as formas declaradas.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn attention_f32(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    output: &mut [f32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    seq_len: usize,
    window: Option<usize>,
    scale: f32,
) {
    // SAFETY: os mesmos contratos de `attention_batch_f32` com lote unitário.
    // `start_position = seq_len - 1` faz o token único atender a `0..seq_len`.
    unsafe {
        attention_batch_f32(
            query,
            keys,
            values,
            output,
            1,
            n_heads,
            n_kv,
            head_dim,
            capacity,
            seq_len - 1,
            window,
            scale,
        );
    }
}

/// Versão paralela da atenção com query única sobre `seq_len` posições.
///
/// # Safety
///
/// Requer CPU com AVX2/FMA e que os slices cubram as formas declaradas.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn attention_pool_f32(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    output: &mut [f32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    seq_len: usize,
    window: Option<usize>,
    scale: f32,
    pool: &SpinPool,
) {
    // SAFETY: mesmos contratos da versão em lote com lote unitário.
    unsafe {
        attention_batch_pool_f32(
            query,
            keys,
            values,
            output,
            1,
            n_heads,
            n_kv,
            head_dim,
            capacity,
            seq_len - 1,
            window,
            scale,
            pool,
        );
    }
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
