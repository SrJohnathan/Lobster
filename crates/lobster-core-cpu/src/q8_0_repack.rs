//! Repack Q8_0 em tiles de oito linhas por oito colunas.
//!
//! Cada bloco de 32 colunas de um grupo de 8 linhas vira um [`PackedBlock`]:
//! oito escalas F16 (uma por linha) seguidas de 8 partes de 32 bytes, onde a
//! parte `p` guarda as colunas `4p..4p+4` das oito linhas (4 bytes por linha).
//! Esse layout permite carregar 32 bytes de peso e multiplicá-los por uma
//! ativação de 4 colunas repetida nas oito linhas, produzindo 8 produtos
//! parciais por instrução inteira (ver `gemm4.rs`).

use std::arch::x86_64::*;
use std::ops::Range;

use lobster_core_quant::q8_0;

use super::Block;
use crate::pool::SpinPool;
use crate::shared_ptr::SharedPtr;
use crate::simd_avx2::dpbusd;

/// Bloco repackado de um grupo de oito linhas (272 bytes, sem padding).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PackedBlock {
    pub(super) scales: [u16; 8],
    pub(super) quants: [u8; 256],
}

/// Peso Q8_0 repackado, com oito linhas por grupo.
pub(crate) struct Packed {
    blocks_per_row: usize,
    data: Vec<PackedBlock>,
}

impl Packed {
    /// Empacota uma matriz completa com linhas múltiplas de oito.
    ///
    /// A preparação percorre os grupos de oito linhas; com `pool`, grupos
    /// distintos são preenchidos em paralelo (cada worker escreve apenas nos
    /// seus grupos). Retorna `None` para formas ou tamanho inválidos.
    pub(super) fn new(
        data: &[u8],
        rows: usize,
        cols: usize,
        pool: Option<&SpinPool>,
    ) -> Option<Self> {
        if rows == 0 || rows % 8 != 0 || cols == 0 || cols % q8_0::BLOCK_VALUES != 0 {
            return None;
        }
        let blocks_per_row = cols / q8_0::BLOCK_VALUES;
        let count = rows.checked_mul(blocks_per_row)?;
        if count.checked_mul(q8_0::BLOCK_BYTES)? != data.len() {
            return None;
        }
        let groups = rows / 8;
        let total = groups * blocks_per_row;
        let mut packed: Vec<PackedBlock> = Vec::new();
        packed.try_reserve_exact(total).ok()?;
        // SAFETY: `total` elementos foram reservados; cada posição é escrita
        // exatamente uma vez por `fill` antes de `set_len`. `PackedBlock` não
        // tem `Drop`, então um pânico (impossível aqui) não vazaria recursos.
        let base = SharedPtr::new(packed.as_mut_ptr());
        let fill = |range: Range<usize>| {
            for group in range {
                for block in 0..blocks_per_row {
                    let value = pack_block(data, group, block, blocks_per_row);
                    // SAFETY: o grupo pertence a um único worker e cada bloco
                    // é escrito uma única vez.
                    unsafe { base.write(group * blocks_per_row + block, value) };
                }
            }
        };
        if let Some(pool) = pool {
            pool.for_each_range(groups, fill);
        } else {
            fill(0..groups);
        }
        // SAFETY: todas as posições em `0..total` foram inicializadas acima.
        unsafe { packed.set_len(total) };
        Some(Self {
            blocks_per_row,
            data: packed,
        })
    }

    /// Blocos repackados do grupo `group` (oito linhas × todas as colunas).
    pub(super) fn group_blocks(&self, group: usize) -> &[PackedBlock] {
        let start = group * self.blocks_per_row;
        &self.data[start..start + self.blocks_per_row]
    }

    /// Calcula oito linhas para uma ativação já quantizada.
    ///
    /// Usa AVX-VNNI quando disponível (pesos deslocados por `w ^ 0x80` e
    /// correção exata por `-128 * soma(qs)`); caso contrário usa
    /// `abs`/`sign`/`maddubs`.
    ///
    /// # Safety
    /// Requer AVX2/FMA/F16C, grupo válido e um bloco de entrada por coluna de bloco.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot(&self, group: usize, input: &[Block]) -> [f32; 8] {
        if super::vnni_enabled() {
            // SAFETY: VNNI, AVX2, FMA e F16C detectados em runtime.
            unsafe { self.dot_vnni(group, input) }
        } else {
            // SAFETY: AVX2, FMA e F16C garantidos pelo repack.
            unsafe { self.dot_avx2(group, input) }
        }
    }

    /// Decode de oito linhas com AVX-VNNI (uma instrução `vpdpbusd` por parte).
    ///
    /// # Safety
    /// Requer AVX2/FMA/F16C/VNNI e um bloco de entrada por coluna de bloco.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_vnni(&self, group: usize, input: &[Block]) -> [f32; 8] {
        let blocks = self.group_blocks(group);
        let mut sum = _mm256_setzero_ps();
        let sign_bit = _mm256_set1_epi8(-128);
        for (w, x) in blocks.iter().zip(input) {
            let mut integer = _mm256_setzero_si256();
            for part in 0..8 {
                // SAFETY: `quants` tem 8 partes de 32 bytes e `qs` 32 bytes.
                unsafe {
                    let weights = _mm256_loadu_si256(w.quants.as_ptr().add(part * 32).cast());
                    let shifted = _mm256_xor_si256(weights, sign_bit);
                    let i = part * 4;
                    let a = i32::from_le_bytes([
                        x.qs[i] as u8,
                        x.qs[i + 1] as u8,
                        x.qs[i + 2] as u8,
                        x.qs[i + 3] as u8,
                    ]);
                    integer = dpbusd(integer, shifted, _mm256_set1_epi32(a));
                }
            }
            // SAFETY: `scales` tem 8 u16 (16 bytes) alinhados a 2 bytes.
            let scales = unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w.scales.as_ptr().cast())) };
            // A correção `-128 * sum` é exata em i32 e o resultado cabe em f32.
            let integer = _mm256_sub_epi32(integer, _mm256_set1_epi32(128 * x.sum));
            sum = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(integer),
                _mm256_mul_ps(scales, _mm256_set1_ps(x.d)),
                sum,
            );
        }
        let mut output = [0.0; 8];
        // SAFETY: output contém oito floats contíguos.
        unsafe { _mm256_storeu_ps(output.as_mut_ptr(), sum) };
        output
    }

    /// Decode de oito linhas com AVX2/FMA (`abs`/`sign`/`maddubs`).
    ///
    /// # Safety
    /// Requer AVX2/FMA/F16C e um bloco de entrada por coluna de bloco.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_avx2(&self, group: usize, input: &[Block]) -> [f32; 8] {
        let blocks = self.group_blocks(group);
        let mut sum = _mm256_setzero_ps();
        for (w, x) in blocks.iter().zip(input) {
            // SAFETY: arrays fixos contêm as oito escalas e os 256 quants.
            unsafe {
                let scales = _mm256_cvtph_ps(_mm_loadu_si128(w.scales.as_ptr().cast()));
                let mut integer = _mm256_setzero_si256();
                for part in 0..8 {
                    let quants = _mm256_loadu_si256(w.quants.as_ptr().add(part * 32).cast());
                    let i = part * 4;
                    let a = i32::from_le_bytes([
                        x.qs[i] as u8,
                        x.qs[i + 1] as u8,
                        x.qs[i + 2] as u8,
                        x.qs[i + 3] as u8,
                    ]);
                    let activations = _mm256_set1_epi32(a);
                    // A ativação está em -127..=127, inclusive quando o peso é -128.
                    let magnitude = _mm256_abs_epi8(quants);
                    let signed = _mm256_sign_epi8(activations, quants);
                    let pairs = _mm256_maddubs_epi16(magnitude, signed);
                    integer =
                        _mm256_add_epi32(integer, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
                }
                sum = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(integer),
                    _mm256_mul_ps(scales, _mm256_set1_ps(x.d)),
                    sum,
                );
            }
        }
        let mut output = [0.0; 8];
        // SAFETY: output contém oito floats contíguos.
        unsafe { _mm256_storeu_ps(output.as_mut_ptr(), sum) };
        output
    }

    /// Calcula oito linhas para quatro ativações quantizadas (bloqueio de 4 tokens).
    ///
    /// # Safety
    /// Requer AVX2/FMA/F16C, grupo válido e um bloco de entrada por coluna de
    /// bloco em cada ativação.
    pub(super) unsafe fn gemm4(&self, group: usize, x: [&[Block]; 4]) -> [[f32; 8]; 4] {
        let blocks = self.group_blocks(group);
        let mut out = [[0.0f32; 8]; 4];
        // SAFETY: o repack só existe com F16C/AVX2/FMA e o grupo é completo.
        unsafe { super::gemm4::run(blocks, x, &mut out) };
        out
    }
}

/// Empacota o bloco `block` do grupo de oito linhas começando em `group * 8`.
fn pack_block(data: &[u8], group: usize, block: usize, blocks_per_row: usize) -> PackedBlock {
    let mut packed = PackedBlock {
        scales: [0; 8],
        quants: [0; 256],
    };
    let source = data.as_ptr();
    for row in 0..8 {
        let src = ((group * 8 + row) * blocks_per_row + block) * q8_0::BLOCK_BYTES;
        // SAFETY: `data` foi validado com `linhas * blocos * 34` bytes; `src`
        // e os 32 bytes seguintes pertencem ao bloco desta linha.
        unsafe {
            let scale = source.add(src).cast::<u16>().read_unaligned();
            packed.scales[row] = u16::from_le(scale);
            let src_quants = source.add(src + 2);
            let dst = packed.quants.as_mut_ptr().add(row * 4);
            for part in 0..8 {
                let value = src_quants.add(part * 4).cast::<u32>().read_unaligned();
                dst.add(part * 32).cast::<u32>().write_unaligned(value);
            }
        }
    }
    packed
}
