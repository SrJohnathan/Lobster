//! Quantização de ativações em blocos Q8_K para os kernels K-quant.
//!
//! Layout portado de `ggml-common.h`/`ggml-quants.c` do llama.cpp (licença
//! MIT): 256 valores por bloco, com escala `d: f32`, 256 quants `int8` e 16
//! somas parciais `bsums: int16` (uma por grupo de 16 quants). É usada pelos
//! kernels AVX2 de Q4_K/Q6_K para multiplicar ativações e pesos em inteiro.

use lobster_core_tensor::F16;

/// Lê um escalar F16 little-endian de um par de bytes.
#[inline]
pub(crate) fn read_f16(bytes: &[u8]) -> f32 {
    F16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
}

/// Bloco Q8_K com 256 valores quantizados.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockQ8K {
    /// Escala do bloco (`1 / iscale`).
    pub(crate) d: f32,
    /// Quants `int8` na ordem dos elementos.
    pub(crate) qs: [i8; 256],
    /// Soma de cada grupo de 16 quants, usada nos termos de mínimo/offset.
    pub(crate) bsums: [i16; 16],
}

/// Quantiza `x` (múltiplo de 256) em blocos Q8_K, substituindo `out`.
pub(crate) fn quantize_row(x: &[f32], out: &mut Vec<BlockQ8K>) {
    out.clear();
    quantize_row_into(x, out);
}

/// Quantiza `x` (múltiplo de 256) em `out`, preenchido exatamente com
/// `x.len() / 256` blocos; com `unsigned_q8`, os quants são deslocados para
/// `u8` (`q + 128`).
///
/// Escreve diretamente na fatia, sem alocar, para permitir que workers
/// paralelos preencham faixas disjuntas do mesmo buffer.
pub(crate) fn quantize_into_encoded(x: &[f32], out: &mut [BlockQ8K], unsigned_q8: bool) {
    debug_assert_eq!(out.len(), x.len() / 256);
    for (chunk, slot) in x.chunks_exact(256).zip(out.iter_mut()) {
        let mut block = quantize_block(chunk);
        if unsigned_q8 {
            shift_qs_unsigned(&mut block.qs);
        }
        *slot = block;
    }
}

/// Acrescenta a `out` os blocos Q8_K de `x` (múltiplo de 256).
pub(crate) fn quantize_row_into(x: &[f32], out: &mut Vec<BlockQ8K>) {
    out.reserve(x.len() / 256);
    for chunk in x.chunks_exact(256) {
        out.push(quantize_block(chunk));
    }
}

/// Acrescenta a `out` os blocos Q8_K de `x` com os quants deslocados para a
/// representação `u8` (`q + 128`, gravado como bytes sem sinal nos `qs`).
///
/// Usado apenas pelos kernels Q6_K repackados: os pesos são gravados
/// centralizados em `i8` e a correção do deslocamento fica no bloco de peso,
/// dispensando a leitura dos `bsums` por token. Os `bsums` continuam com a
/// soma dos quants assinados, mas esses kernels não os leem.
pub(crate) fn quantize_row_unsigned_into(x: &[f32], out: &mut Vec<BlockQ8K>) {
    out.reserve(x.len() / 256);
    for chunk in x.chunks_exact(256) {
        let mut block = quantize_block(chunk);
        shift_qs_unsigned(&mut block.qs);
        out.push(block);
    }
}

/// Converte in-place os quants assinados para bytes `q + 128` (XOR do bit de
/// sinal).
fn shift_qs_unsigned(qs: &mut [i8; 256]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd_avx2::available() {
        // SAFETY: AVX2/FMA detectados em runtime; `qs` tem 256 bytes.
        unsafe {
            shift_qs_unsigned_avx2(qs);
        }
        return;
    }
    for quant in qs.iter_mut() {
        *quant = (*quant as u8 ^ 0x80) as i8;
    }
}

/// Versão AVX2 da conversão para a representação sem sinal dos quants.
///
/// # Safety
/// Requer AVX2; `qs` tem exatamente 256 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shift_qs_unsigned_avx2(qs: &mut [i8; 256]) {
    let mask = std::arch::x86_64::_mm256_set1_epi8(-128i8);
    let ptr = qs.as_mut_ptr();
    for offset in (0..256).step_by(32) {
        // SAFETY: `offset + 32 <= 256`, dentro do array contíguo.
        unsafe {
            let value = std::arch::x86_64::_mm256_loadu_si256(
                ptr.add(offset).cast::<std::arch::x86_64::__m256i>(),
            );
            let shifted = std::arch::x86_64::_mm256_xor_si256(value, mask);
            std::arch::x86_64::_mm256_storeu_si256(
                ptr.add(offset).cast::<std::arch::x86_64::__m256i>(),
                shifted,
            );
        }
    }
}

/// Quantiza um bloco de 256 ativações; valores não finitos viram zero.
fn quantize_block(chunk: &[f32]) -> BlockQ8K {
    #[cfg(target_arch = "x86_64")]
    if crate::simd_avx2::available() {
        // SAFETY: AVX2/FMA detectados em runtime e o bloco tem 256 elementos.
        return unsafe { crate::simd_avx2::quantize_block_avx2(chunk) };
    }
    quantize_block_scalar(chunk)
}

/// Referência escalar da quantização Q8_K de 256 ativações.
pub(crate) fn quantize_block_scalar(chunk: &[f32]) -> BlockQ8K {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &raw in chunk {
        let value = if raw.is_finite() { raw } else { 0.0 };
        let abs = value.abs();
        if abs > amax {
            amax = abs;
            max = value;
        }
    }
    let mut block = BlockQ8K {
        d: 0.0,
        qs: [0; 256],
        bsums: [0; 16],
    };
    if amax == 0.0 {
        return block;
    }
    let iscale = -127.0 / max;
    for (slot, &raw) in block.qs.iter_mut().zip(chunk.iter()) {
        let value = if raw.is_finite() { raw } else { 0.0 };
        let scaled = iscale * value;
        // Arredonda para o inteiro mais próximo com conversão direta,
        // evitando uma chamada de biblioteca por elemento.
        let rounded = if scaled >= 0.0 {
            (scaled + 0.5) as i32
        } else {
            (scaled - 0.5) as i32
        };
        *slot = rounded.clamp(-127, 127) as i8;
    }
    for (group, bsum) in block.bsums.iter_mut().enumerate() {
        let mut sum = 0i32;
        for &quant in &block.qs[group * 16..group * 16 + 16] {
            sum += i32::from(quant);
        }
        *bsum = sum as i16;
    }
    block.d = 1.0 / iscale;
    block
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiza_bloco_e_preserva_escala() {
        let mut values = vec![0.0f32; 256];
        for (index, value) in values.iter_mut().enumerate() {
            *value = ((index as f32) * 0.1).sin();
        }
        let block = quantize_block(&values);
        assert!(block.d > 0.0);
        let mut max_error = 0.0f32;
        for (original, quant) in values.iter().zip(block.qs.iter()) {
            let decoded = block.d * f32::from(*quant);
            max_error = max_error.max((original - decoded).abs());
        }
        assert!(max_error < 0.01, "erro máximo {max_error}");
        for (group, bsum) in block.bsums.iter().enumerate() {
            let expected: i32 = block.qs[group * 16..group * 16 + 16]
                .iter()
                .map(|quant| i32::from(*quant))
                .sum();
            assert_eq!(i32::from(*bsum), expected);
        }
    }

    #[test]
    fn bloco_nulo_fica_zerado() {
        let block = quantize_block(&[0.0f32; 256]);
        assert_eq!(block.d, 0.0);
        assert!(block.qs.iter().all(|quant| *quant == 0));
        assert!(block.bsums.iter().all(|sum| *sum == 0));
    }

    #[test]
    fn quantize_into_encoded_bate_com_variantes_vec() {
        let values: Vec<f32> = (0..768)
            .map(|index| ((index as f32) * 0.13).cos() * 0.4)
            .collect();
        for unsigned_q8 in [false, true] {
            let mut expected = Vec::new();
            if unsigned_q8 {
                quantize_row_unsigned_into(&values, &mut expected);
            } else {
                quantize_row_into(&values, &mut expected);
            }
            let mut actual = vec![
                BlockQ8K {
                    d: 0.0,
                    qs: [0; 256],
                    bsums: [0; 16],
                };
                3
            ];
            quantize_into_encoded(&values, &mut actual, unsigned_q8);
            for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a.d.to_bits(), e.d.to_bits(), "bloco {index}");
                assert_eq!(a.qs, e.qs, "bloco {index}");
                assert_eq!(a.bsums, e.bsums, "bloco {index}");
            }
        }
    }

    #[test]
    fn quantiza_deslocado_equivale_ao_assinado_mais_128() {
        let values: Vec<f32> = (0..512)
            .map(|index| ((index as f32) * 0.21).sin() * 0.7)
            .collect();
        let mut signed = Vec::new();
        quantize_row_into(&values, &mut signed);
        let mut shifted = Vec::new();
        quantize_row_unsigned_into(&values, &mut shifted);
        assert_eq!(signed.len(), shifted.len());
        for (signed, shifted) in signed.iter().zip(shifted.iter()) {
            assert_eq!(signed.d.to_bits(), shifted.d.to_bits());
            for (bytes, unsigned) in signed.qs.iter().zip(shifted.qs.iter()) {
                let expected = (*bytes as u8) ^ 0x80;
                assert_eq!(*unsigned as u8, expected);
            }
        }
    }

    #[test]
    fn avx2_bate_com_referencia_escalar() {
        let mut values: Vec<f32> = (0..256)
            .map(|index| ((index as f32) * 0.37).sin() * (0.2 + (index % 7) as f32 * 0.1))
            .collect();
        let reference = quantize_block_scalar(&values);
        let fast = quantize_block(&values);
        assert_eq!(reference.d.to_bits(), fast.d.to_bits());
        assert_eq!(reference.qs, fast.qs);
        assert_eq!(reference.bsums, fast.bsums);

        // Empate simétrico e valor não finito usam o mesmo fallback.
        values[0] = 2.5;
        values[1] = -2.5;
        let reference = quantize_block_scalar(&values);
        let fast = quantize_block(&values);
        assert_eq!(reference.qs, fast.qs);
        values[2] = f32::NAN;
        let reference = quantize_block_scalar(&values);
        let fast = quantize_block(&values);
        assert_eq!(reference.qs, fast.qs);
        assert_eq!(reference.bsums, fast.bsums);
    }
}
