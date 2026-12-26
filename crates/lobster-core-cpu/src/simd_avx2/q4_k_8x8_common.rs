//! Peças comuns dos kernels AVX2 para Q4_K repackado em 8×8.
//!
//! Porte de `ggml-cpu/arch/x86/repack.cpp` do llama.cpp (licença MIT). Os
//! vetores `rhs` guardam, em cada registro de 256 bits, quatro linhas do peso
//! com 8 bytes cada (duas linhas por metade de 128 bits), na ordem
//! `[0, 4, 1, 5, 2, 6, 3, 7]` esperada pelas máscaras de shuffle.

use std::arch::x86_64::*;

use lobster_core_tensor::F16;

/// Deslocamento em bytes do campo `d` no bloco repackado.
pub(super) const D_OFFSET: usize = 0;
/// Deslocamento em bytes do campo `dmin` no bloco repackado.
pub(super) const DMIN_OFFSET: usize = 16;
/// Deslocamento em bytes das escalas no bloco repackado.
pub(super) const SCALES_OFFSET: usize = 32;
/// Deslocamento em bytes dos quants no bloco repackado.
pub(super) const QS_OFFSET: usize = 128;
/// Tamanho em bytes de um bloco repackado (8 linhas × 256 colunas).
pub(super) const BLOCK_BYTES: usize = 1152;

/// Carrega os 8 `d` (reordenados para as lanes) e os 8 `dmin` usando F16C.
///
/// # Safety
/// Requer AVX2, FMA e F16C; `block_ptr` aponta para um bloco de 1152 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn load_block_scales_f16c(block_ptr: *const u8) -> (__m256, __m256) {
    // Reordena os 8 half-floats de `d` de [0,1,2,3,4,5,6,7] para [0,4,1,5,2,6,3,7].
    let d_perm = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
    // SAFETY: `D_OFFSET + 16 == DMIN_OFFSET` e `DMIN_OFFSET + 16 == 32 <= 1152`.
    unsafe {
        let d_bits = _mm_loadu_si128(block_ptr.add(D_OFFSET).cast::<__m128i>());
        let dmin_bits = _mm_loadu_si128(block_ptr.add(DMIN_OFFSET).cast::<__m128i>());
        let d_reordered = _mm_shuffle_epi8(d_bits, d_perm);
        (_mm256_cvtph_ps(d_reordered), _mm256_cvtph_ps(dmin_bits))
    }
}

/// Carrega os 8 `d` (reordenados para as lanes) e os 8 `dmin` em software.
///
/// Caminho de fallback para CPUs x86_64 com AVX2/FMA sem a extensão F16C.
///
/// # Safety
/// Requer AVX2/FMA; `block_ptr` aponta para um bloco de 1152 bytes.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn load_block_scales_scalar(block_ptr: *const u8) -> (__m256, __m256) {
    // SAFETY: `D_OFFSET + 16 == DMIN_OFFSET` e `DMIN_OFFSET + 16 == 32 <= 1152`.
    unsafe {
        let read_half = |offset: usize| -> f32 {
            let bits = u16::from_le(block_ptr.add(offset).cast::<u16>().read_unaligned());
            F16::from_bits(bits).to_f32()
        };
        let d = [
            read_half(D_OFFSET),
            read_half(D_OFFSET + 4 * 2),
            read_half(D_OFFSET + 2),
            read_half(D_OFFSET + 5 * 2),
            read_half(D_OFFSET + 2 * 2),
            read_half(D_OFFSET + 6 * 2),
            read_half(D_OFFSET + 3 * 2),
            read_half(D_OFFSET + 7 * 2),
        ];
        let dmin = [
            read_half(DMIN_OFFSET),
            read_half(DMIN_OFFSET + 2),
            read_half(DMIN_OFFSET + 2 * 2),
            read_half(DMIN_OFFSET + 3 * 2),
            read_half(DMIN_OFFSET + 4 * 2),
            read_half(DMIN_OFFSET + 5 * 2),
            read_half(DMIN_OFFSET + 6 * 2),
            read_half(DMIN_OFFSET + 7 * 2),
        ];
        (_mm256_loadu_ps(d.as_ptr()), _mm256_loadu_ps(dmin.as_ptr()))
    }
}

/// Desempacota 12 bytes de escalas/mínimos em pares `(escala, mínimo)`.
///
/// # Safety
/// Requer AVX2/FMA; `chunk_ptr` aponta para 12 bytes válidos de escalas.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn unpack_mins_scales(chunk_ptr: *const u8) -> __m128i {
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    // SAFETY: `chunk_ptr` tem 12 bytes válidos (três `u32` possivelmente desalinhados).
    let (w0, w1, w2) = unsafe {
        (
            u32::from_le(chunk_ptr.cast::<u32>().read_unaligned()),
            u32::from_le(chunk_ptr.add(4).cast::<u32>().read_unaligned()),
            u32::from_le(chunk_ptr.add(8).cast::<u32>().read_unaligned()),
        )
    };
    let u3 = ((w2 >> 4) & KMASK2) | (((w1 >> 6) & KMASK3) << 4);
    let u2 = w1 & KMASK1;
    let u1 = (w2 & KMASK2) | (((w0 >> 6) & KMASK3) << 4);
    let u0 = w0 & KMASK1;
    _mm_set_epi32(u3 as i32, u2 as i32, u1 as i32, u0 as i32)
}

/// Desempacota os dois pares `(escalas, mínimos)` de 12 bytes do sub-bloco.
///
/// # Safety
/// Requer AVX2/FMA; `block_ptr` aponta para 1152 bytes e `sb < 4`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn unpack_scale_pairs(block_ptr: *const u8, sb: usize) -> (__m128i, __m128i) {
    // SAFETY: `SCALES_OFFSET + sb * 24 + 24 <= 128 <= 1152`.
    unsafe {
        let base = block_ptr.add(SCALES_OFFSET + sb * 24);
        (unpack_mins_scales(base), unpack_mins_scales(base.add(12)))
    }
}

/// Extrai os mínimos dos dois sub-blocos na ordem de lanes dos kernels.
///
/// # Safety
/// Requer AVX2/FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn mins_from_scale_pairs(ms0: __m128i, ms1: __m128i) -> __m256i {
    _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(
        _mm_shuffle_epi32::<78>(ms0),
        _mm_shuffle_epi32::<78>(ms1),
    ))
}

/// Decodifica as escalas e mínimos do par de sub-blocos `sb` (0..4).
///
/// Retorna `(escalas_do_1o, escalas_do_2o, mins_dos_dois)` já na ordem de
/// lanes dos kernels AVX2 (duas cópias i16 por linha, uma por par de colunas).
///
/// # Safety
/// Requer AVX2/FMA; `block_ptr` aponta para 1152 bytes e `sb < 4`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn decode_scales(block_ptr: *const u8, sb: usize) -> (__m256i, __m256i, __m256i) {
    // SAFETY: repassado pelo chamador; `sb < 4`.
    let (ms0, ms1) = unsafe { unpack_scale_pairs(block_ptr, sb) };
    let scalemask = _mm_setr_epi8(0, 0, 4, 4, 1, 1, 5, 5, 2, 2, 6, 6, 3, 3, 7, 7);
    let scales0 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(ms0, scalemask));
    let scales1 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(ms1, scalemask));
    // SAFETY: os pares foram desempacotados dentro dos limites do bloco.
    let mins = unsafe { mins_from_scale_pairs(ms0, ms1) };
    (scales0, scales1, mins)
}

/// Decodifica escalas i32 (uma por linha) e mínimos para o caminho VNNI.
///
/// O `vpdpbusd` acumula um i32 por linha em cada dword, então as escalas não
/// precisam ser duplicadas em pares i16 como no caminho AVX2.
///
/// # Safety
/// Requer AVX2/FMA; `block_ptr` aponta para 1152 bytes e `sb < 4`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn decode_scales_i32(
    block_ptr: *const u8,
    sb: usize,
) -> (__m256i, __m256i, __m256i) {
    // SAFETY: repassado pelo chamador; `sb < 4`.
    let (ms0, ms1) = unsafe { unpack_scale_pairs(block_ptr, sb) };
    // Ordem das lanes de saída: linhas [0, 4, 1, 5, 2, 6, 3, 7].
    let scalemask = _mm_setr_epi8(0, 4, 1, 5, 2, 6, 3, 7, 0, 0, 0, 0, 0, 0, 0, 0);
    let scales0 = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(ms0, scalemask));
    let scales1 = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(ms1, scalemask));
    // SAFETY: os pares foram desempacotados dentro dos limites do bloco.
    let mins = unsafe { mins_from_scale_pairs(ms0, ms1) };
    (scales0, scales1, mins)
}

/// Carrega 4 bytes de ativação Q8_K e replica em todas as 8 lanes de 32 bits.
///
/// # Safety
/// Requer AVX2/FMA; `qs_ptr` aponta para uma janela válida de 4 bytes.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn broadcast_q8_i32(qs_ptr: *const i8, offset: usize) -> __m256i {
    // SAFETY: `offset + 4 <= 256` garantido pelo chamador dentro de `BlockQ8K::qs`.
    let value = unsafe { qs_ptr.add(offset).cast::<i32>().read_unaligned() };
    _mm256_set1_epi32(value)
}

/// Intercala um par de vetores de quants (`0123`, `4567`) em `(first, second)`.
///
/// Como `and`/`srli_epi16` operam por lane/word, fazer o blend antes da máscara
/// produz exatamente os mesmos nibbles baixos e altos com menos registradores.
///
/// # Safety
/// Requer AVX2/FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn interleave_rhs(raw0123: __m256i, raw4567: __m256i) -> (__m256i, __m256i) {
    let first = _mm256_blend_epi32::<170>(raw0123, _mm256_shuffle_epi32::<177>(raw4567));
    let second = _mm256_blend_epi32::<170>(_mm256_shuffle_epi32::<177>(raw0123), raw4567);
    (first, second)
}

/// Soma os `bsums` de 16 valores do bloco Q8_K aos pares, duplicados nos
/// dois lanes de 128 bits.
///
/// # Safety
/// Requer AVX2/FMA; `bsums` tem 16 elementos.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn q8_sums(bsums: &[i16; 16]) -> __m256i {
    // SAFETY: `bsums` tem 32 bytes contíguos.
    unsafe {
        let sums = _mm256_loadu_si256(bsums.as_ptr().cast::<__m256i>());
        let hadd = _mm_hadd_epi16(
            _mm256_castsi256_si128(sums),
            _mm256_extracti128_si256::<1>(sums),
        );
        let low = _mm256_castsi128_si256(hadd);
        _mm256_permute2f128_si256::<0>(low, low)
    }
}

/// Avança os `bsums` pares para o próximo par de sub-blocos.
///
/// # Safety
/// Requer AVX2/FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn advance_q8_sums(q8s: __m256i) -> __m256i {
    _mm256_srli_si256::<4>(q8s)
}

/// Termo de mínimos: `madd(bsums do par, mins)` no arranjo das lanes.
///
/// # Safety
/// Requer AVX2/FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn min_term(q8s: __m256i, mins: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_shuffle_epi32::<0>(q8s), mins)
}

/// Reordena as lanes dos acumuladores e grava os 8 resultados das linhas.
///
/// # Safety
/// Requer AVX2/FMA; `out` tem 8 posições válidas.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn store_group(acc_row: __m256, acc_min: __m256, out: *mut f32) {
    let mask = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    // SAFETY: o chamador garante `out[0..8]` gravável e desalinhado é aceito.
    unsafe {
        let ordered = _mm256_permutevar8x32_ps(acc_row, mask);
        _mm256_storeu_ps(out, _mm256_sub_ps(ordered, acc_min));
    }
}
