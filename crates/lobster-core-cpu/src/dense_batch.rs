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
    if !simd_avx2::available() || rows.saturating_mul(cols).saturating_mul(batch) < 1_000_000 {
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
    let (Some(x), Some(y)) = (input.as_f32(), output.as_f32_mut()) else {
        return false;
    };
    if let Some(pool) = backend.pool() {
        let workers = pool.threads();
        let target = SharedPtr::new(y.as_mut_ptr());
        pool.execute(move |worker| {
            let chunk = batch.div_ceil(workers);
            let start = (worker * chunk).min(batch);
            let end = ((worker + 1) * chunk).min(batch);
            // SAFETY: cada worker recebe uma faixa disjunta de tokens dentro de y.
            let out = unsafe { target.slice_mut(start * rows, (end - start) * rows) };
            fill(weights, x, out, cols, rows, start);
        });
    } else {
        fill(weights, x, y, cols, rows, 0);
    }
    true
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
