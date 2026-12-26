//! Kernels AVX2/FMA para a matemática escalar do Gemma 4 (RoPE, GELU e RMS).
//!
//! Só é compilado em `x86_64`; o chamador verifica `available()` em runtime.
//! As contas seguem as referências escalares de `math.rs` dentro de tolerâncias
//! explícitas nos testes de cada submódulo.

use std::arch::x86_64::*;

mod exp;
mod gelu;
mod rms;
mod rope;
mod softcap;

pub(super) use gelu::gelu_mul;
pub(super) use rms::rms;
pub(super) use rope::rope;
pub(super) use softcap::softcap;

/// Indica se a CPU suporta AVX2 e FMA (detecção em runtime).
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Soma os oito valores de um vetor AVX2 (usada nos testes e no RMS).
///
/// # Safety
/// Requer CPU com AVX2/FMA e usa apenas o registrador recebido.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps(value: __m256) -> f32 {
    let mut half = _mm_add_ps(
        _mm256_castps256_ps128(value),
        _mm256_extractf128_ps::<1>(value),
    );
    half = _mm_add_ps(half, _mm_movehl_ps(half, half));
    half = _mm_add_ss(half, _mm_movehdup_ps(half));
    _mm_cvtss_f32(half)
}
