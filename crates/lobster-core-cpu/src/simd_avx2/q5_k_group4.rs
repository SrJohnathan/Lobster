//! Produto escalar Q5_K × 4×Q8_K com AVX2/FMA (bloqueio de 4 tokens).

use std::arch::x86_64::*;

use lobster_core_quant::q5_k;

use crate::q8k::{BlockQ8K, read_f16};
use crate::simd_avx2::{K4_SHUFFLE, f16c_available, hsum_float_8, read_f16_f16c};

/// Carrega a máscara de shuffle das escalas do par `index`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_scale_shuffle(index: usize) -> __m256i {
    // SAFETY: `index < 8`, dentro dos 256 bytes de `K4_SHUFFLE`.
    unsafe {
        let pointer = K4_SHUFFLE.as_ptr().add(index * 32).cast::<__m256i>();
        _mm256_loadu_si256(pointer)
    }
}

/// Produto escalar de uma linha Q5_K com 4 ativações Q8_K (mesma linha de peso).
///
/// Decodifica escalas, mínimos, quinto bit e nibbles do bloco de peso uma única
/// vez e os reutiliza para os 4 tokens, reduzindo o custo por token no prefill.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA; `row` precisa ter blocos Q5_K completos e cada
/// `q8[t]` o mesmo número de blocos Q8_K.
pub(crate) unsafe fn q5_k_q8_k_group4_avx2(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    if f16c_available() {
        // SAFETY: `f16c_available()` confirmou AVX2, FMA e F16C em runtime.
        unsafe { q5_k_q8_k_group4_f16c(row, q8, out) };
    } else {
        // SAFETY: o chamador garantiu AVX2 e FMA em runtime.
        unsafe { q5_k_q8_k_group4_scalar_d(row, q8, out) };
    }
}

/// Corpo do produto escalar Q5_K × 4×Q8_K parametrizado pela leitura de `d`/`dmin`.
macro_rules! q5_k_group4_body {
    ($row:expr, $q8:expr, $out:expr, $read_d:expr) => {{
        const KMASK1: u32 = 0x3f3f_3f3f;
        const KMASK2: u32 = 0x0f0f_0f0f;
        const KMASK3: u32 = 0x0303_0303;
        let m4 = _mm256_set1_epi8(0x0F);
        let m1 = _mm256_set1_epi8(1);
        let mzero = _mm_setzero_si128();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut summs0 = 0.0f32;
        let mut summs1 = 0.0f32;
        let mut summs2 = 0.0f32;
        let mut summs3 = 0.0f32;
        let blocks = $row.len() / q5_k::BLOCK_BYTES;
        debug_assert!($q8.iter().all(|tokens| tokens.len() >= blocks));
        let row_ptr = $row.as_ptr();

        for b in 0..blocks {
            // SAFETY: `b < blocks`, `block_ptr` tem 176 bytes e cada `q8[t][b]` é válido.
            unsafe {
                let block_ptr = row_ptr.add(b * q5_k::BLOCK_BYTES);
                let d_w = $read_d(block_ptr);
                let dmin_w = $read_d(block_ptr.add(2));
                let mut utmp = [
                    u32::from_le(block_ptr.add(4).cast::<u32>().read_unaligned()),
                    u32::from_le(block_ptr.add(8).cast::<u32>().read_unaligned()),
                    u32::from_le(block_ptr.add(12).cast::<u32>().read_unaligned()),
                    0u32,
                ];
                utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
                let uaux = utmp[1] & KMASK1;
                utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
                utmp[2] = uaux;
                utmp[0] &= KMASK1;
                let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
                    utmp[3] as i32,
                    utmp[2] as i32,
                    utmp[1] as i32,
                    utmp[0] as i32,
                ));
                let mins = _mm256_extracti128_si256::<1>(mins_and_scales);
                let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
                let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);

                let y0 = $q8[0].get_unchecked(b);
                let y1 = $q8[1].get_unchecked(b);
                let y2 = $q8[2].get_unchecked(b);
                let y3 = $q8[3].get_unchecked(b);

                // Mesma ordem do kernel de um token: `bsums` reduz a escalar e
                // o termo `dmin` é somado em f32 a cada bloco.
                let min_term = |y: &BlockQ8K| {
                    let q8sums = _mm256_loadu_si256(y.bsums.as_ptr().cast::<__m256i>());
                    let q8s = _mm_hadd_epi16(
                        _mm256_castsi256_si128(q8sums),
                        _mm256_extracti128_si256::<1>(q8sums),
                    );
                    let prod = _mm_madd_epi16(mins, q8s);
                    let hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
                    _mm_cvtsi128_si32(hsum) as f32
                };
                summs0 += (-y0.d * dmin_w) * min_term(y0);
                summs1 += (-y1.d * dmin_w) * min_term(y1);
                summs2 += (-y2.d * dmin_w) * min_term(y2);
                summs3 += (-y3.d * dmin_w) * min_term(y3);

                let hbits = _mm256_loadu_si256(block_ptr.add(16).cast::<__m256i>());
                let qs = block_ptr.add(48);
                let mut sumi0 = _mm256_setzero_si256();
                let mut sumi1 = _mm256_setzero_si256();
                let mut sumi2 = _mm256_setzero_si256();
                let mut sumi3 = _mm256_setzero_si256();
                for j in 0..4 {
                    let sub_low = 2 * j;
                    let sub_high = sub_low + 1;
                    let scale_low = _mm256_shuffle_epi8(scales, load_scale_shuffle(sub_low));
                    let scale_high = _mm256_shuffle_epi8(scales, load_scale_shuffle(sub_high));
                    let q5bits = _mm256_loadu_si256(qs.add(j * 32).cast::<__m256i>());

                    let low_low = _mm256_and_si256(q5bits, m4);
                    let mask_low = _mm256_set1_epi8(1i8 << sub_low);
                    let bit_low = _mm256_and_si256(
                        _mm256_srl_epi16(
                            _mm256_and_si256(hbits, mask_low),
                            _mm_cvtsi32_si128(sub_low as i32),
                        ),
                        m1,
                    );
                    let q5_low = _mm256_add_epi8(low_low, _mm256_slli_epi16::<4>(bit_low));

                    let low_high = _mm256_and_si256(_mm256_srli_epi16::<4>(q5bits), m4);
                    let mask_high = _mm256_set1_epi8(1i8 << sub_high);
                    let bit_high = _mm256_and_si256(
                        _mm256_srl_epi16(
                            _mm256_and_si256(hbits, mask_high),
                            _mm_cvtsi32_si128(sub_high as i32),
                        ),
                        m1,
                    );
                    let q5_high = _mm256_add_epi8(low_high, _mm256_slli_epi16::<4>(bit_high));

                    let q_off = j * 64;
                    // Soma o par baixo/alto por `j` antes de acumular, como o
                    // kernel de um token, para manter a mesma ordem numérica.
                    let add_pair = |sumi: &mut __m256i, y: &BlockQ8K| {
                        let low = _mm256_madd_epi16(
                            scale_low,
                            _mm256_maddubs_epi16(
                                q5_low,
                                _mm256_loadu_si256(y.qs.as_ptr().add(q_off).cast::<__m256i>()),
                            ),
                        );
                        let high = _mm256_madd_epi16(
                            scale_high,
                            _mm256_maddubs_epi16(
                                q5_high,
                                _mm256_loadu_si256(y.qs.as_ptr().add(q_off + 32).cast::<__m256i>()),
                            ),
                        );
                        *sumi = _mm256_add_epi32(*sumi, _mm256_add_epi32(low, high));
                    };
                    add_pair(&mut sumi0, y0);
                    add_pair(&mut sumi1, y1);
                    add_pair(&mut sumi2, y2);
                    add_pair(&mut sumi3, y3);
                }
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0.d * d_w), _mm256_cvtepi32_ps(sumi0), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1.d * d_w), _mm256_cvtepi32_ps(sumi1), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(y2.d * d_w), _mm256_cvtepi32_ps(sumi2), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(y3.d * d_w), _mm256_cvtepi32_ps(sumi3), acc3);
            }
        }
        // SAFETY: AVX2/FMA garantidos pelo chamador.
        unsafe {
            $out[0] = hsum_float_8(acc0) + summs0;
            $out[1] = hsum_float_8(acc1) + summs1;
            $out[2] = hsum_float_8(acc2) + summs2;
            $out[3] = hsum_float_8(acc3) + summs3;
        }
    }};
}

/// Caminho Q5_K × 4×Q8_K usando F16C para converter `d` e `dmin`.
///
/// # Safety
/// Requer CPU com AVX2, FMA e F16C.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q5_k_q8_k_group4_f16c(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    q5_k_group4_body!(row, q8, out, |ptr: *const u8| read_f16_f16c(ptr));
}

/// Caminho Q5_K × 4×Q8_K sem F16C (fallback em software).
///
/// # Safety
/// Requer CPU com AVX2 e FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn q5_k_q8_k_group4_scalar_d(row: &[u8], q8: &[&[BlockQ8K]; 4], out: &mut [f32; 4]) {
    q5_k_group4_body!(row, q8, out, |ptr: *const u8| read_f16(
        std::slice::from_raw_parts(ptr, 2)
    ));
}
