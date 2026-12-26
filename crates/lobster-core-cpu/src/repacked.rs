//! Interface comum dos pesos quantizados repackados em 8×8 para o prefill.
//!
//! Q4_K e Q6_K usam layouts de bloco e kernels distintos, mas compartilham a
//! mesma organização em grupos de 8 linhas, o que permite despachar o
//! `mat_mul` em lote pelo mesmo caminho em `ops_quant_batch`. O decode usa
//! apenas o GEMV Q4_K (o Q6_K bruto é mais barato em banda para um token).

use crate::q6_k_8x8_cache::RepackedQ6K;
use crate::q8k::BlockQ8K;
use crate::repack_cache::RepackedQ4K;

/// Matriz quantizada repackada em grupos de 8 linhas, para o prefill.
pub(crate) trait RepackedWeight: Send + Sync {
    /// Quantidade de linhas da matriz original.
    fn rows(&self) -> usize;
    /// Quantidade de colunas da matriz original.
    fn columns(&self) -> usize;
    /// Quantidade de grupos de 8 linhas.
    fn row_groups(&self) -> usize;
    /// Quantidade de blocos de 256 colunas por linha.
    fn blocks_per_row(&self) -> usize;
    /// Bytes contíguos do grupo `group` (8 linhas × todas as colunas).
    fn group(&self, group: usize) -> &[u8];

    /// Indica se os kernels de prefill deste peso esperam ativações Q8_K com os
    /// quants deslocados para `u8` (`q8k::quantize_row_unsigned_into`).
    fn uses_unsigned_q8(&self) -> bool {
        false
    }

    /// Produto de um grupo 8×8 com 4 tokens Q8_K.
    ///
    /// # Safety
    /// Requer CPU com AVX2 e FMA; `group` tem `blocks_per_row() * bytes do
    /// bloco repackado` bytes e cada `q8[t]` tem ao menos `blocks_per_row()`
    /// blocos.
    unsafe fn gemm4(
        &self,
        group: &[u8],
        blocks: usize,
        q8: &[&[BlockQ8K]; 4],
        out: &mut [[f32; 8]; 4],
    );

    /// Produto de um grupo 8×8 com 16 tokens Q8_K.
    ///
    /// O padrão mantém o comportamento de `gemm4` chamado em quatro grupos de
    /// 4 tokens; implementações com tile de 16 tokens reutilizam o peso
    /// desempacotado entre os quatro grupos.
    ///
    /// # Safety
    /// Requer CPU com AVX2 e FMA; `group` tem `blocks_per_row() * bytes do
    /// bloco repackado` bytes e cada `q8[t]` tem ao menos `blocks_per_row()`
    /// blocos.
    unsafe fn gemm16(
        &self,
        group: &[u8],
        blocks: usize,
        q8: &[&[BlockQ8K]; 16],
        out: &mut [[f32; 8]; 16],
    ) {
        for rp in 0..4 {
            let base = rp * 4;
            let q8_4 = [q8[base], q8[base + 1], q8[base + 2], q8[base + 3]];
            let mut values = [[0.0f32; 8]; 4];
            // SAFETY: repassado pelo chamador; blocos completos e AVX2+FMA.
            unsafe { self.gemm4(group, blocks, &q8_4, &mut values) };
            out[base..base + 4].copy_from_slice(&values);
        }
    }
}

impl RepackedWeight for RepackedQ4K {
    fn rows(&self) -> usize {
        RepackedQ4K::rows(self)
    }

    fn columns(&self) -> usize {
        RepackedQ4K::columns(self)
    }

    fn row_groups(&self) -> usize {
        RepackedQ4K::row_groups(self)
    }

    fn blocks_per_row(&self) -> usize {
        RepackedQ4K::blocks_per_row(self)
    }

    fn group(&self, group: usize) -> &[u8] {
        RepackedQ4K::group(self, group)
    }

    unsafe fn gemm4(
        &self,
        group: &[u8],
        blocks: usize,
        q8: &[&[BlockQ8K]; 4],
        out: &mut [[f32; 8]; 4],
    ) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: repassado pelo chamador; o repack só existe com AVX2+FMA.
        unsafe {
            crate::simd_avx2::q4_k_8x8_q8_k_gemm4_avx2(group, blocks, q8, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (group, blocks, q8, out);
    }

    unsafe fn gemm16(
        &self,
        group: &[u8],
        blocks: usize,
        q8: &[&[BlockQ8K]; 16],
        out: &mut [[f32; 8]; 16],
    ) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: repassado pelo chamador; o repack só existe com AVX2+FMA.
        unsafe {
            crate::simd_avx2::q4_k_8x8_q8_k_gemm16_avx2(group, blocks, q8, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (group, blocks, q8, out);
    }
}

impl RepackedWeight for RepackedQ6K {
    fn uses_unsigned_q8(&self) -> bool {
        true
    }

    fn rows(&self) -> usize {
        RepackedQ6K::rows(self)
    }

    fn columns(&self) -> usize {
        RepackedQ6K::columns(self)
    }

    fn row_groups(&self) -> usize {
        RepackedQ6K::row_groups(self)
    }

    fn blocks_per_row(&self) -> usize {
        RepackedQ6K::blocks_per_row(self)
    }

    fn group(&self, group: usize) -> &[u8] {
        RepackedQ6K::group(self, group)
    }

    unsafe fn gemm4(
        &self,
        group: &[u8],
        blocks: usize,
        q8: &[&[BlockQ8K]; 4],
        out: &mut [[f32; 8]; 4],
    ) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: repassado pelo chamador; o repack só existe com AVX2+FMA.
        unsafe {
            crate::simd_avx2::q6_k_8x8_q8_k_gemm4_avx2(group, blocks, q8, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (group, blocks, q8, out);
    }
}
