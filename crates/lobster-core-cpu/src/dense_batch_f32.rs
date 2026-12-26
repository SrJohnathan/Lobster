//! Produto denso F32 em lote com microkernel AVX2/FMA bloqueado.
//!
//! O caminho anterior calculava um token por vez, relendo a matriz de pesos
//! inteira para cada token do lote. Aqui um bloco de 4 linhas de peso é
//! mantido em cache enquanto dois tokens são acumulados em oito registradores
//! YMM, reduzindo o tráfego de pesos em `batch / 2` vezes. O processamento é
//! distribuído por blocos de linhas, que escrevem posições disjuntas de saída.

use std::arch::x86_64::*;
use std::ops::Range;

use crate::pool::SpinPool;
use crate::shared_ptr::SharedPtr;
use crate::simd_avx2::hsum_float_8;

/// Linhas de peso processadas por bloco do microkernel.
const ROWS_PER_BLOCK: usize = 4;

/// Aplica o produto denso F32 `saida[t] = peso * entrada[t]` em todos os tokens.
///
/// Processa as linhas em blocos de 4 com AVX2/FMA e usa `dot_f32` somente para
/// o resto de linhas (`rows % 4`). Requer CPU com AVX2 e FMA (verificado pelo
/// chamador) e dimensões compatíveis com os buffers.
pub(crate) fn mat_mul(
    weight: &[f32],
    input: &[f32],
    target: &SharedPtr<f32>,
    rows: usize,
    cols: usize,
    batch: usize,
    pool: Option<&SpinPool>,
) {
    let full_blocks = rows / ROWS_PER_BLOCK;
    let work = |range: Range<usize>| {
        // SAFETY: o chamador confirmou AVX2/FMA e as dimensões dos buffers;
        // cada bloco escreve apenas nas suas 4 linhas em cada token.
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
            // SAFETY: `dot_f32` requer AVX2/FMA, confirmados pelo chamador, e
            // slices de mesmo comprimento `cols`; escrita exclusiva na linha.
            let value = unsafe { crate::dense_simd::dot_f32(w_row, x) };
            // SAFETY: `row` está dentro de `rows` e cada token é escrito uma vez.
            unsafe {
                target.write(t * rows + row, value);
            }
        }
    }
}

/// Preenche os blocos de 4 linhas de `blocks` com o microkernel AVX2/FMA.
///
/// # Safety
/// Requer AVX2 e FMA; `weight` tem `rows * cols`, `input` tem `batch * cols`,
/// `blocks` está em `0..rows / 4` e `target` cobre `batch * rows` posições.
#[target_feature(enable = "avx2,fma")]
unsafe fn fill_blocks_avx2(
    weight: &[f32],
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
                        let vw = _mm256_loadu_ps(ptr.add(k));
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
                        let w = *ptr.add(k);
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
                        let vw = _mm256_loadu_ps(ptr.add(k));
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
                        sums[row] += *ptr.add(k) * a;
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
