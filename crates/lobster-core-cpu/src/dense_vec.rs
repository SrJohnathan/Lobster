//! Produto matriz-vetor denso com kernels AVX2/FMA e pool opcional.
//!
//! Complementa `dense_batch` (matriz-matriz em lote) para o caso de um único
//! token: pesos F32 usam `dot_f32` e pesos F16 usam `dot_f16` (F16C). Entradas
//! ou saídas F16, CPUs sem AVX2 e formatos não densos retornam `false` para o
//! chamador usar o caminho escalar genérico.

use lobster_core_tensor::{F16, Tensor};

use crate::dense_simd;
use crate::pool::SpinPool;
use crate::shared_ptr::SharedPtr;
use crate::simd_avx2;

/// Trabalho mínimo (`linhas * colunas`) para paralelizar o `mat_vec` denso.
///
/// Em 1536×256 (393 mil operações, como `inp_gate`/`proj` do Gemma 4) o ganho
/// com o pool já compensa o despacho; matrizes menores ficam em série.
pub(crate) const DENSE_PARALLEL_MIN_WORK: usize = 200_000;

#[derive(Clone, Copy)]
enum Weight<'a> {
    F32(&'a [f32]),
    F16(&'a [F16]),
}

// Seleciona a visão tipada do peso quando há kernel SIMD disponível.
fn weights(weight: &Tensor) -> Option<Weight<'_>> {
    if let Some(values) = weight.as_f32() {
        return Some(Weight::F32(values));
    }
    if simd_avx2::f16c_available() {
        if let Some(values) = weight.as_f16() {
            return Some(Weight::F16(values));
        }
    }
    None
}

// Calcula as linhas `start..start + output.len()` de `weight * x`.
fn fill(weight: Weight<'_>, x: &[f32], output: &mut [f32], cols: usize, start: usize) {
    for (offset, slot) in output.iter_mut().enumerate() {
        let row = start + offset;
        let range = row * cols..(row + 1) * cols;
        // SAFETY: o despacho confirmou AVX2/FMA (e F16C para F16) e `range`
        // cobre exatamente `cols` elementos do peso; `x` tem `cols` valores.
        *slot = unsafe {
            match weight {
                Weight::F32(w) => dense_simd::dot_f32(&w[range], x),
                Weight::F16(w) => dense_simd::dot_f16(&w[range], x),
            }
        };
    }
}

/// Produto denso em série; retorna `false` se o caminho escalar for necessário.
pub(crate) fn mat_vec(weight: &Tensor, input: &Tensor, output: &mut Tensor) -> bool {
    if !simd_avx2::available() {
        return false;
    }
    let Some(weight_values) = weights(weight) else {
        return false;
    };
    let (Some(x), Some(out)) = (input.as_f32(), output.as_f32_mut()) else {
        return false;
    };
    let cols = weight.shape().dims()[1];
    fill(weight_values, x, out, cols, 0);
    true
}

/// Produto denso paralelo por faixas de linhas; retorna `false` se o caminho
/// escalar for necessário.
pub(crate) fn mat_vec_parallel(
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
    pool: &SpinPool,
) -> bool {
    if !simd_avx2::available() {
        return false;
    }
    let Some(weight_values) = weights(weight) else {
        return false;
    };
    let (Some(x), Some(out)) = (input.as_f32(), output.as_f32_mut()) else {
        return false;
    };
    let dims = weight.shape().dims();
    let (rows, cols) = (dims[0], dims[1]);
    let base = SharedPtr::new(out.as_mut_ptr());
    pool.for_each_range(rows, move |range| {
        // SAFETY: cada worker escreve apenas nas suas linhas [start, end),
        // dentro de `rows` posições da saída validada.
        let slice = unsafe { base.slice_mut(range.start, range.end - range.start) };
        fill(weight_values, x, slice, cols, range.start);
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use lobster_core_tensor::Shape;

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

    #[test]
    fn mat_vec_denso_bate_com_referencia_em_serie_e_paralelo() {
        if !simd_avx2::available() {
            return;
        }
        // 512 × 512 = 262.144 operações, acima do limiar paralelo.
        let (rows, cols) = (512usize, 512usize);
        let weight_values = values(0x1111, rows * cols);
        let input_values = values(0x2222, cols);
        let weight =
            Tensor::from_f32(Shape::new(vec![rows, cols]), weight_values.clone()).expect("peso");
        let input =
            Tensor::from_f32(Shape::new(vec![cols]), input_values.clone()).expect("entrada");
        let mut serial = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        let mut parallel = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        assert!(mat_vec(&weight, &input, &mut serial));
        let pool = SpinPool::new(3).expect("pool");
        assert!(mat_vec_parallel(&weight, &input, &mut parallel, &pool));
        for row in 0..rows {
            let expected: f32 = weight_values[row * cols..(row + 1) * cols]
                .iter()
                .zip(&input_values)
                .map(|(a, b)| a * b)
                .sum();
            for actual in [
                serial.as_f32().expect("F32")[row],
                parallel.as_f32().expect("F32")[row],
            ] {
                assert!(
                    (actual - expected).abs() < 1e-4 * (1.0 + expected.abs()),
                    "linha {row}: {actual} vs {expected}"
                );
            }
        }
    }
}
