//! Produto escalar Q6_K × Q8_K com AVX2/FMA (com dispatch opcional F16C).

use std::arch::x86_64::*;

use lobster_core_quant::q6_k;

use crate::q8k::{BlockQ8K, read_f16};
use crate::simd_avx2::{K6_SHUFFLE, f16c_available, hsum_float_8, read_f16_f16c};

/// Carrega a máscara de shuffle das escalas do grupo `index`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_scale_shuffle(index: usize) -> __m128i {
    // SAFETY: `index < 8`, dentro dos 128 bytes de `K6_SHUFFLE`.
    unsafe {
        let pointer = K6_SHUFFLE.as_ptr().add(index * 16).cast::<__m128i>();
        _mm_loadu_si128(pointer)
    }
}

/// Produto escalar de uma linha Q6_K com ativações Q8_K usando AVX2/FMA.
///
/// `row` contém blocos Q6_K completos e `q8` o mesmo número de blocos Q8_K.
///
/// # Safety
///
/// Requer CPU com AVX2 e FMA (verificado pelo chamador via `available()`).
pub(crate) unsafe fn q6_k_q8_k_avx2(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    if f16c_available() && vnni_enabled() {
        // SAFETY: F16C e AVX-VNNI foram detectados, além de AVX2/FMA.
        return unsafe { q6_k_q8_k_vnni(row, q8) };
    }
    if f16c_available() {
        // SAFETY: `f16c_available()` confirmou AVX2, FMA e F16C em runtime.
        unsafe { q6_k_q8_k_f16c(row, q8) }
    } else {
        // SAFETY: o chamador garantiu AVX2 e FMA em runtime.
        unsafe { q6_k_q8_k_scalar_d(row, q8) }
    }
}

// CPUID.7.1:EAX[4] indica AVX-VNNI. AVX2/FMA/F16C já foram
// validados pelo despacho, incluindo o suporte do sistema aos registradores YMM.
fn vnni_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // SAFETY: CPUID é disponível em x86_64 e a folha 7 informa a subfolha máxima.
        #[allow(unused_unsafe)]
        unsafe {
            let max = __cpuid(0).eax;
            if max < 7 {
                return false;
            }
            let leaf = __cpuid_count(7, 0);
            leaf.eax >= 1 && (__cpuid_count(7, 1).eax & (1 << 4)) != 0
        }
    })
}

// O caminho experimental é opt-in até demonstrar ganho em modelos reais.
fn vnni_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("LOBSTER_CPU_VNNI").as_deref() == Some(std::ffi::OsStr::new("1"))
            && vnni_available()
    })
}

// Soma quatro produtos u8 × i8 por lane. Os valores Q6_K estão em 0..63,
// portanto cada soma cabe em i32. A correção de zero ocorre no chamador.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_vnni(quants: __m256i, input: __m256i) -> __m256i {
    let mut sum = _mm256_setzero_si256();
    // SAFETY: o chamador verificou AVX-VNNI e o sistema habilitou YMM.
    // A forma VEX mantém compatibilidade com Rust 1.85 sem intrínsecos novos.
    unsafe {
        std::arch::asm!(
            "{{vex}} vpdpbusd {sum}, {quants}, {input}",
            sum = inout(ymm_reg) sum,
            quants = in(ymm_reg) quants,
            input = in(ymm_reg) input,
            options(pure, nomem, nostack)
        );
    }
    sum
}

// Cada vetor contém dois grupos de 16 valores, com escalas i8 distintas.
macro_rules! q6_product {
    ($vnni:expr, $scales:expr, $index:expr, $quants:expr, $input:expr) => {{
        let pair = _mm_shuffle_epi8($scales, load_scale_shuffle($index));
        if $vnni {
            let lo = _mm_cvtsi128_si32(pair) as u8 as i8 as i32;
            let hi = _mm_cvtsi128_si32(_mm_srli_si128::<8>(pair)) as u8 as i8 as i32;
            let scales = _mm256_setr_epi32(lo, lo, lo, lo, hi, hi, hi, hi);
            _mm256_mullo_epi32(dot_vnni($quants, $input), scales)
        } else {
            _mm256_madd_epi16(
                _mm256_cvtepi8_epi16(pair),
                _mm256_maddubs_epi16($quants, $input),
            )
        }
    }};
}

/// Corpo do produto escalar Q6_K × Q8_K parametrizado pela conversão de `d`.
macro_rules! q6_k_dot_body {
    ($row:expr, $q8:expr, $read_d:expr, $vnni:expr) => {{
        let m3 = _mm256_set1_epi8(3);
        let m12 = _mm256_set1_epi8(12);
        let m15 = _mm256_set1_epi8(15);
        let m48 = _mm256_set1_epi8(48);
        let m192 = _mm256_set1_epi8(-64);
        let mut acc = _mm256_setzero_ps();
        let blocks = ($row.len() / q6_k::BLOCK_BYTES).min($q8.len());
        let row_ptr = $row.as_ptr();

        for b in 0..blocks {
            // SAFETY: `b < blocks`, logo `block_ptr` tem 210 bytes e `y` é válido.
            unsafe {
                let block_ptr = row_ptr.add(b * q6_k::BLOCK_BYTES);
                let y = $q8.get_unchecked(b);
                let d = y.d * $read_d(block_ptr.add(208));
                let ql = block_ptr;
                let qh = block_ptr.add(128);
                let scales = _mm_loadu_si128(block_ptr.add(192).cast::<__m128i>());
                let scales_16 = _mm256_cvtepi8_epi16(scales);
                let q8sums = _mm256_loadu_si256(y.bsums.as_ptr().cast::<__m256i>());
                let q8sclsub = _mm256_slli_epi32::<5>(_mm256_madd_epi16(q8sums, scales_16));

                let mut sumi = _mm256_setzero_si256();
                let mut scale_index = 0usize;
                for half in 0..2 {
                    let q4bits1 = _mm256_loadu_si256(ql.add(half * 64).cast::<__m256i>());
                    let q4bits2 = _mm256_loadu_si256(ql.add(half * 64 + 32).cast::<__m256i>());
                    let q4bits_h = _mm256_loadu_si256(qh.add(half * 32).cast::<__m256i>());

                    let q4_0 = _mm256_or_si256(
                        _mm256_and_si256(q4bits1, m15),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(q4bits_h, m3)),
                    );
                    let q4_1 = _mm256_or_si256(
                        _mm256_and_si256(q4bits2, m15),
                        _mm256_slli_epi16::<2>(_mm256_and_si256(q4bits_h, m12)),
                    );
                    let q4_2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits1), m15),
                        _mm256_and_si256(q4bits_h, m48),
                    );
                    let q4_3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits2), m15),
                        _mm256_srli_epi16::<2>(_mm256_and_si256(q4bits_h, m192)),
                    );

                    let q8_base = y.qs.as_ptr().add(half * 128);
                    let p0 = q6_product!(
                        $vnni,
                        scales,
                        scale_index + 0,
                        q4_0,
                        _mm256_loadu_si256(q8_base.add(0).cast::<__m256i>())
                    );
                    let p1 = q6_product!(
                        $vnni,
                        scales,
                        scale_index + 1,
                        q4_1,
                        _mm256_loadu_si256(q8_base.add(32).cast::<__m256i>())
                    );
                    let p2 = q6_product!(
                        $vnni,
                        scales,
                        scale_index + 2,
                        q4_2,
                        _mm256_loadu_si256(q8_base.add(64).cast::<__m256i>())
                    );
                    let p3 = q6_product!(
                        $vnni,
                        scales,
                        scale_index + 3,
                        q4_3,
                        _mm256_loadu_si256(q8_base.add(96).cast::<__m256i>())
                    );
                    scale_index += 4;
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p2, p3));
                }
                sumi = _mm256_sub_epi32(sumi, q8sclsub);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
            }
        }
        // SAFETY: AVX2/FMA garantidos pelo chamador.
        unsafe { hsum_float_8(acc) }
    }};
}

/// Caminho Q6_K × Q8_K usando F16C para converter `d`.
///
/// # Safety
/// Requer CPU com AVX2, FMA e F16C.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6_k_q8_k_f16c(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    q6_k_dot_body!(row, q8, |ptr: *const u8| read_f16_f16c(ptr), false)
}

/// Caminho Q6_K × Q8_K sem F16C (fallback de conversão de `d` em software).
///
/// # Safety
/// Requer CPU com AVX2 e FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn q6_k_q8_k_scalar_d(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    q6_k_dot_body!(
        row,
        q8,
        |ptr: *const u8| read_f16(std::slice::from_raw_parts(ptr, 2)),
        false
    )
}

/// Calcula Q6_K × Q8_K usando AVX-VNNI e F16C.
///
/// # Safety
/// Requer AVX2, FMA, F16C e AVX-VNNI disponíveis na CPU.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6_k_q8_k_vnni(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    q6_k_dot_body!(row, q8, |ptr: *const u8| read_f16_f16c(ptr), true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{q8k::quantize_row, q8k_ref, simd_avx2};

    // Dados determinísticos com sinais e escalas variados.
    fn fixture() -> (Vec<u8>, Vec<BlockQ8K>) {
        let weights: Vec<f32> = (0..4096)
            .map(|i| ((i * 37 % 251) as f32 - 125.0) / 64.0)
            .collect();
        let input: Vec<f32> = (0..4096)
            .map(|i| ((i * 71 % 239) as f32 - 119.0) / 128.0)
            .collect();
        let mut row = vec![0; weights.len() / q6_k::BLOCK_VALUES * q6_k::BLOCK_BYTES];
        q6_k::quantize_row(&weights, &mut row).expect("blocos Q6_K válidos");
        let mut q8 = Vec::new();
        quantize_row(&input, &mut q8);
        (row, q8)
    }

    #[test]
    fn vnni_concorda_com_avx2_e_referencia() {
        if !simd_avx2::f16c_available() || !vnni_available() {
            return;
        }
        let (row, q8) = fixture();
        // SAFETY: os recursos foram detectados e os buffers contêm blocos completos.
        let (vnni, avx2) = unsafe { (q6_k_q8_k_vnni(&row, &q8), q6_k_q8_k_f16c(&row, &q8)) };
        let reference = q8k_ref::dot_q6_k_q8_k(&row, &q8);
        let tolerance = 1e-4 * (1.0 + reference.abs());
        assert!((vnni - reference).abs() <= tolerance);
        assert!((vnni - avx2).abs() <= tolerance);
    }

    #[test]
    #[ignore = "microbenchmark local em release"]
    fn medir_vnni_contra_avx2() {
        if !simd_avx2::f16c_available() || !vnni_available() {
            eprintln!("AVX-VNNI indisponível");
            return;
        }
        let (row, q8) = fixture();
        for round in 0..7 {
            for vnni in [round % 2 == 0, round % 2 != 0] {
                let start = std::time::Instant::now();
                for _ in 0..100_000 {
                    // SAFETY: os recursos e os blocos foram validados acima.
                    unsafe {
                        let row = std::hint::black_box(&row);
                        let q8 = std::hint::black_box(&q8);
                        let result = if vnni {
                            q6_k_q8_k_vnni(row, q8)
                        } else {
                            q6_k_q8_k_f16c(row, q8)
                        };
                        std::hint::black_box(result);
                    }
                }
                eprintln!(
                    "round={round} vnni={vnni} ms={}",
                    start.elapsed().as_millis()
                );
            }
        }
    }
}
