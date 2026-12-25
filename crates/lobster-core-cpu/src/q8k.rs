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

/// Acrescenta a `out` os blocos Q8_K de `x` (múltiplo de 256).
pub(crate) fn quantize_row_into(x: &[f32], out: &mut Vec<BlockQ8K>) {
    out.reserve(x.len() / 256);
    for chunk in x.chunks_exact(256) {
        out.push(quantize_block(chunk));
    }
}

/// Quantiza um bloco de 256 ativações; valores não finitos viram zero.
fn quantize_block(chunk: &[f32]) -> BlockQ8K {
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
}
