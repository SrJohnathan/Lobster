//! Matmul denso F16/F32 em lote com despacho AVX2 e pool opcional.

use lobster_core_tensor::{F16, Tensor};

use crate::{cpu::CpuBackend, dense_simd, shared_ptr::SharedPtr, simd_avx2};

#[derive(Clone, Copy)]
enum Weight<'a> {
    F32(&'a [f32]),
    F16(&'a [F16]),
}

// Retorna false quando o formato ou a CPU exigem o caminho escalar.
pub(crate) fn mat_mul(
    backend: &CpuBackend,
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
) -> bool {
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    let batch = input.shape().dims()[0];
    if !simd_avx2::available() {
        return false;
    }
    let weights = if let Some(w) = weight.as_f32() {
        Weight::F32(w)
    } else if simd_avx2::f16c_available() {
        let Some(w) = weight.as_f16() else {
            return false;
        };
        Weight::F16(w)
    } else {
        return false;
    };
    let (Some(x), Some(y_buf)) = (input.as_f32(), output.as_f32_mut()) else {
        return false;
    };
    let y = y_buf.as_mut_ptr();
    if dense_blocked_enabled() {
        let target = SharedPtr::new(y);
        match weights {
            Weight::F32(w) => {
                super::dense_batch_f32::mat_mul(w, x, &target, rows, cols, batch, backend.pool());
                return true;
            }
            Weight::F16(w) => {
                super::dense_batch_f16::mat_mul(w, x, &target, rows, cols, batch, backend.pool());
                return true;
            }
        }
    }
    if let Some(pool) = backend.pool() {
        let workers = pool.threads();
        let target = SharedPtr::new(y);
        pool.execute(move |worker| {
            let chunk = batch.div_ceil(workers);
            let start = (worker * chunk).min(batch);
            let end = ((worker + 1) * chunk).min(batch);
            // SAFETY: cada worker recebe uma faixa disjunta de tokens dentro de y.
            let out = unsafe { target.slice_mut(start * rows, (end - start) * rows) };
            fill(weights, x, out, cols, rows, start);
        });
    } else {
        // SAFETY: sem pool, o chamador é o único escritor de `batch * rows`.
        let out = unsafe { std::slice::from_raw_parts_mut(y, batch * rows) };
        fill(weights, x, out, cols, rows, 0);
    }
    true
}

// `LOBSTER_DENSE_BLOCKED=0` força o caminho antigo (token a token) para A/B.
fn dense_blocked_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("LOBSTER_DENSE_BLOCKED").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

// Cada linha de entrada produz uma linha de saída contígua.
fn fill(
    weight: Weight<'_>,
    input: &[f32],
    output: &mut [f32],
    cols: usize,
    rows: usize,
    start: usize,
) {
    for (t, dest) in output.chunks_exact_mut(rows).enumerate() {
        let x = &input[(start + t) * cols..(start + t + 1) * cols];
        for (row, value) in dest.iter_mut().enumerate() {
            let range = row * cols..(row + 1) * cols;
            // SAFETY: o despacho confirmou as extensões SIMD e os slices têm cols elementos.
            *value = unsafe {
                match weight {
                    Weight::F32(w) => dense_simd::dot_f32(&w[range], x),
                    Weight::F16(w) => dense_simd::dot_f16(&w[range], x),
                }
            };
        }
    }
}
