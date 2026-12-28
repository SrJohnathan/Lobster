//! Kernels AVX2/FMA para as operações escalares do Qwen4.
//!
//! Recorrência delta net, exponencial vetorizada e as normas/sigmoides das
//! hyper-connections. Só é compilado em `x86_64`; o chamador verifica
//! `available()` em runtime e cai na referência escalar quando o kernel não se
//! aplica.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

mod delta;
mod exp;
mod hc;
mod qsa;
mod ssm;

pub(super) use delta::delta_recurrence;
pub(super) use hc::{combine, grouped_rms_norm, sigmoid_mix};
pub(super) use qsa::{indexer_score, selected_attention};
pub(super) use ssm::{conv_silu, gated_norm_heads, l2_norm_heads};

/// Indica se a CPU suporta AVX2 e FMA (detecção em runtime).
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Soma os oito valores de um vetor AVX2.
///
/// # Safety
/// Requer CPU com AVX2/FMA e usa apenas o registrador recebido.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn hsum_ps(value: __m256) -> f32 {
    let mut half = _mm_add_ps(
        _mm256_castps256_ps128(value),
        _mm256_extractf128_ps::<1>(value),
    );
    half = _mm_add_ps(half, _mm_movehl_ps(half, half));
    half = _mm_add_ss(half, _mm_movehdup_ps(half));
    _mm_cvtss_f32(half)
}
