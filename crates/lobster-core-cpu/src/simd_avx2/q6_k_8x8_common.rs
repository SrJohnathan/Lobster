//! Peças comuns dos kernels AVX2/VNNI para Q6_K repackado em 8×8 expandido.
//!
//! O layout repackado (`q6_k_8x8`) guarda cada grupo de 16 colunas em
//! `scales[grupo * 8 + linha]` e os quants centralizados em pedaços de 4
//! colunas por linha. Os auxiliares abaixo carregam escalas e `d` já na ordem
//! das lanes dos kernels e concentram a diferença entre `vpdpbusd` e o
//! fallback AVX2.
//!
//! Os kernels multiplicam a ativação Q8_K **sem sinal** (`q + 128`, gerada por
//! `q8k::quantize_row_unsigned_into`) pelo peso **assinado** (`q - 32`): o
//! `vpdpbusd` exige o primeiro operando sem sinal e o segundo assinado, e a
//! correção do deslocamento da ativação já está gravada no bloco de peso.

use std::arch::x86_64::*;

use lobster_core_tensor::F16;

use super::{dpbusd, vnni_available};
use crate::q6_k_8x8::{D_OFFSET, GROUP_ROWS, SCALES_OFFSET};

/// Indica se o kernel Q6_K 8×8 deve usar AVX-VNNI quando disponível.
///
/// `LOBSTER_Q6_K_VNNI=0` força o fallback AVX2 para comparação A/B.
pub(super) fn vnni_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        vnni_available()
            && std::env::var_os("LOBSTER_Q6_K_VNNI").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Carrega os 8 `d` (F16) do bloco repackado convertidos para F32 via F16C.
///
/// # Safety
/// Requer AVX2 e F16C; `block_ptr` aponta para um bloco repackado completo.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn load_d_f16c(block_ptr: *const u8) -> __m256 {
    // SAFETY: `D_OFFSET + 16 <= BLOCK_BYTES` no bloco repackado.
    unsafe {
        let halfs = _mm_loadu_si128(block_ptr.add(D_OFFSET).cast::<__m128i>());
        _mm256_cvtph_ps(halfs)
    }
}

/// Carrega os 8 `d` (F16) do bloco repackado convertidos em software.
///
/// Caminho de fallback para x86_64 com AVX2/FMA sem F16C.
///
/// # Safety
/// Requer AVX2/FMA; `block_ptr` aponta para um bloco repackado completo.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn load_d_scalar(block_ptr: *const u8) -> __m256 {
    let mut values = [0.0f32; GROUP_ROWS];
    // SAFETY: `D_OFFSET + row * 2` está dentro dos 16 bytes de `d` do bloco.
    unsafe {
        for (row, slot) in values.iter_mut().enumerate() {
            let bits = u16::from_le(
                block_ptr
                    .add(D_OFFSET + row * 2)
                    .cast::<u16>()
                    .read_unaligned(),
            );
            *slot = F16::from_bits(bits).to_f32();
        }
        _mm256_loadu_ps(values.as_ptr())
    }
}

/// Carrega as 8 escalas i8 do grupo `group` e as estende para i32.
///
/// # Safety
/// Requer AVX2; `block_ptr` aponta para um bloco repackado e `group < 16`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn load_scales_i32(block_ptr: *const u8, group: usize) -> __m256i {
    // SAFETY: `SCALES_OFFSET + group * 8 + 8 <= 144 <= BLOCK_BYTES`.
    unsafe {
        let bytes = _mm_loadl_epi64(
            block_ptr
                .add(SCALES_OFFSET + group * GROUP_ROWS)
                .cast::<__m128i>(),
        );
        _mm256_cvtepi8_epi32(bytes)
    }
}

/// Replica 4 bytes de ativação Q8_K em todas as 8 lanes de 32 bits.
///
/// # Safety
/// Requer AVX2; `qs_ptr` aponta para `BlockQ8K::qs` e `offset + 4 <= 256`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn broadcast_q8(qs_ptr: *const i8, offset: usize) -> __m256i {
    // SAFETY: o chamador garante a janela de 4 bytes dentro de `qs`.
    let value = unsafe { qs_ptr.add(offset).cast::<i32>().read_unaligned() };
    _mm256_set1_epi32(value)
}

/// Soma quatro produtos por linha com AVX-VNNI: ativação `u8` × peso `i8`.
///
/// # Safety
/// Requer AVX2 e AVX-VNNI; `input` contém bytes sem sinal (bit pattern `q+128`)
/// e `weights` contém quants assinados em `-32..=31`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_vnni(acc: __m256i, weights: __m256i, input: __m256i) -> __m256i {
    // `vpdpbusd` multiplica o primeiro operando (unsigned) pelo segundo
    // (signed); por isso a ativação entra como primeiro operando.
    // SAFETY: o chamador garante AVX-VNNI.
    unsafe { dpbusd(acc, input, weights) }
}

/// Soma quatro produtos por linha com o fallback AVX2: ativação `u8` × peso
/// `i8`.
///
/// `maddubs` multiplica bytes aos pares sem saturar (máximo
/// `255 × 32 × 2 = 16320`), e `madd_epi16` com uns soma os pares em i32.
///
/// # Safety
/// Requer AVX2; `input` contém bytes sem sinal e `weights` quants assinados em
/// `-32..=31`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_avx2(acc: __m256i, weights: __m256i, input: __m256i) -> __m256i {
    let pairs = _mm256_maddubs_epi16(input, weights);
    let ones = _mm256_set1_epi16(1);
    _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones))
}
