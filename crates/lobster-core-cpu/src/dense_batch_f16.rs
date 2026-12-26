//! Produto denso F16 em lote com microkernel AVX2/FMA/F16C bloqueado.
//!
//! Espelha [`crate::dense_batch_f32`]: um bloco de 4 linhas de peso F16 é
//! mantido em cache enquanto dois tokens são acumulados, convertendo os pesos
//! com `vcvtph2ps` (F16C). Isso reduz o tráfego de pesos em `batch / 2` vezes
//! e mantém o caminho de prefill competitivo com os pesos F32.

use std::arch::x86_64::*;
use std::ops::Range;

use lobster_core_tensor::F16;

use crate::pool::SpinPool;
use crate::shared_ptr::SharedPtr;
use crate::simd_avx2::hsum_float_8;

/// Linhas de peso processadas por bloco do microkernel.
const ROWS_PER_BLOCK: usize = 4;

/// Aplica o produto denso F16 `saida[t] = peso * entrada[t]` em todos os tokens.
///
/// Processa as linhas em blocos de 4 com AVX2/FMA/F16C e usa `dot_f16`
/// somente para o resto de linhas (`rows % 4`). Requer CPU com AVX2, FMA e
/// F16C (verificado pelo chamador) e dimensões compatíveis com os buffers.
pub(crate) fn mat_mul(
    weight: &[F16],
    input: &[f32],
    target: &SharedPtr<f32>,
    rows: usize,
    cols: usize,
    batch: usize,
    pool: Option<&SpinPool>,
) {
    let full_blocks = rows / ROWS_PER_BLOCK;
    let work = |range: Range<usize>| {
        // SAFETY: o chamador confirmou AVX2/FMA/F16C e as dimensões dos
        // buffers; cada bloco escreve apenas nas suas 4 linhas por token.
        unsafe {
            fill_blocks_avx2(weight, input, target, range, rows, cols, batch);
        }
    };
    if let Some(pool) = pool {
        pool.for_each_range(full_blocks, work);
    } else {
        work(0..full_blocks);
    }

    // Linhas restantes (menos de 4): custo pequeno, mantém o caminho simples.
    let tail_rows = full_blocks * ROWS_PER_BLOCK;
    for row in tail_rows..rows {
        let w_row = &weight[row * cols..(row + 1) * cols];
        for t in 0..batch {
            let x = &input[t * cols..(t + 1) * cols];
            // SAFETY: `dot_f16` requer AVX2/FMA/F16C, confirmados pelo
            // chamador, e slices de mesmo comprimento `cols`.
            let value = unsafe { crate::dense_simd::dot_f16(w_row, x) };
            // SAFETY: `row` está dentro de `rows` e cada token é escrito uma vez.
            unsafe {
                target.write(t * rows + row, value);
            }
        }
    }
}

/// Preenche os blocos de 4 linhas de `blocks` com o microkernel AVX2/FMA/F16C.
///
/// # Safety
/// Requer AVX2, FMA e F16C; `weight` tem `rows * cols`, `input` tem
/// `batch * cols`, `blocks` está em `0..rows / 4` e `target` cobre
/// `batch * rows` posições.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn fill_blocks_avx2(
    weight: &[F16],
    input: &[f32],
    target: &SharedPtr<f32>,
    blocks: Range<usize>,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    let vector_cols = cols / 8 * 8;
    for block in blocks {
        let row0 = block * ROWS_PER_BLOCK;
        // SAFETY: `block < rows / 4` garante `row0 + 3 < rows`; os índices
        // `k < cols` ficam dentro de cada linha e cada worker escreve apenas
        // nas linhas `row0..row0 + 4` de cada token.
        unsafe {
            let wptr = weight.as_ptr();
            let xptr = input.as_ptr();
            let row_ptrs = [
                wptr.add(row0 * cols),
                wptr.add((row0 + 1) * cols),
                wptr.add((row0 + 2) * cols),
                wptr.add((row0 + 3) * cols),
            ];
            let mut t = 0usize;
            while t + 1 < batch {
                let x0 = xptr.add(t * cols);
                let x1 = xptr.add((t + 1) * cols);
                let mut acc = [_mm256_setzero_ps(); 8];
                let mut k = 0usize;
                while k < vector_cols {
                    let vx0 = _mm256_loadu_ps(x0.add(k));
                    let vx1 = _mm256_loadu_ps(x1.add(k));
                    for (row, ptr) in row_ptrs.iter().enumerate() {
                        // SAFETY: `k + 8 <= cols`, então 8 F16 (16 bytes)
                        // cabem na linha `row`.
                        let vw = _mm256_cvtph_ps(_mm_loadu_si128(ptr.add(k).cast::<__m128i>()));
                        acc[row * 2] = _mm256_fmadd_ps(vw, vx0, acc[row * 2]);
                        acc[row * 2 + 1] = _mm256_fmadd_ps(vw, vx1, acc[row * 2 + 1]);
                    }
                    k += 8;
                }
                let mut sums = [0.0f32; 8];
                for (slot, vector) in sums.iter_mut().zip(acc.iter()) {
                    *slot = hsum_float_8(*vector);
                }
                let mut k = vector_cols;
                while k < cols {
                    let a = *x0.add(k);
                    let b = *x1.add(k);
                    for (row, ptr) in row_ptrs.iter().enumerate() {
                        let w = (*ptr.add(k)).to_f32();
                        sums[row * 2] += w * a;
                        sums[row * 2 + 1] += w * b;
                    }
                    k += 1;
                }
                for row in 0..4 {
                    target.write(t * rows + row0 + row, sums[row * 2]);
                    target.write((t + 1) * rows + row0 + row, sums[row * 2 + 1]);
                }
                t += 2;
            }
            if t < batch {
                let x0 = xptr.add(t * cols);
                let mut acc = [_mm256_setzero_ps(); 4];
                let mut k = 0usize;
                while k < vector_cols {
                    let vx = _mm256_loadu_ps(x0.add(k));
                    for (row, ptr) in row_ptrs.iter().enumerate() {
                        // SAFETY: `k + 8 <= cols`, então 8 F16 (16 bytes)
                        // cabem na linha `row`.
                        let vw = _mm256_cvtph_ps(_mm_loadu_si128(ptr.add(k).cast::<__m128i>()));
                        acc[row] = _mm256_fmadd_ps(vw, vx, acc[row]);
                    }
                    k += 8;
                }
                let mut sums = [0.0f32; 4];
                for (slot, vector) in sums.iter_mut().zip(acc.iter()) {
                    *slot = hsum_float_8(*vector);
                }
                let mut k = vector_cols;
                while k < cols {
                    let a = *x0.add(k);
                    for (row, ptr) in row_ptrs.iter().enumerate() {
                        sums[row] += (*ptr.add(k)).to_f32() * a;
                    }
                    k += 1;
                }
                for (row, &sum) in sums.iter().enumerate() {
                    target.write(t * rows + row0 + row, sum);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Referência escalar do produto denso F16, na ordem simples das somas.
    fn reference(
        weight: &[F16],
        input: &[f32],
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0; batch * rows];
        for t in 0..batch {
            for row in 0..rows {
                let mut sum = 0.0;
                for k in 0..cols {
                    sum += weight[row * cols + k].to_f32() * input[t * cols + k];
                }
                out[t * rows + row] = sum;
            }
        }
        out
    }

    #[test]
    fn mat_mul_f16_bloqueado_bate_com_referencia() {
        if !crate::simd_avx2::f16c_available() {
            return;
        }
        // 9 linhas (2 blocos + resto), 17 colunas (2 vetores + resto) e 5
        // tokens (2 pares + ímpar) exercitam todos os ramos do microkernel.
        let (rows, cols, batch) = (9usize, 17usize, 5usize);
        let weight: Vec<F16> = (0..rows * cols)
            .map(|i| F16::from_f32(((i * 37) % 43) as f32 / 23.0 - 0.5))
            .collect();
        let input: Vec<f32> = (0..batch * cols)
            .map(|i| ((i * 13) % 29) as f32 / 11.0 - 0.7)
            .collect();
        let mut output = vec![0.0f32; batch * rows];
        let target = SharedPtr::new(output.as_mut_ptr());
        mat_mul(&weight, &input, &target, rows, cols, batch, None);
        let expected = reference(&weight, &input, rows, cols, batch);
        for (index, (actual, expected)) in output.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-4,
                "índice {index}: {actual} vs {expected}"
            );
        }
    }
}
