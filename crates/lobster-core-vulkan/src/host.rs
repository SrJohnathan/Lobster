//! Conversões entre tensores do Core (F32/F16/quantizado) e bytes para a GPU.
//!
//! O backend Vulkan desta fase transfere cada operando em cada chamada e usa
//! buffers F32 no shader. Tensores densos F16 são convertidos no host para F32
//! antes do upload e a saída é convertida de volta. Pesos quantizados são
//! enviados crus (sem expansão) e decodificados no shader.

use lobster_core_tensor::{F16, Tensor};

/// Converte um tensor denso (F32/F16) em bytes F32 little-endian.
pub(crate) fn dense_to_f32_bytes(tensor: &Tensor) -> Vec<u8> {
    if let Some(values) = tensor.as_f32() {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    } else if let Some(values) = tensor.as_f16() {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_f32().to_le_bytes());
        }
        bytes
    } else {
        let values = tensor.to_f32();
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

/// Escreve bytes F32 little-endian em um tensor denso, convertendo para F16 se preciso.
///
/// `bytes` precisa ter exatamente `4 * tensor.len()` bytes.
pub(crate) fn write_dense_from_f32_bytes(tensor: &mut Tensor, bytes: &[u8]) {
    let count = tensor.len();
    if let Some(out) = tensor.as_f32_mut() {
        for (index, slot) in out.iter_mut().enumerate() {
            let offset = index * 4;
            *slot = f32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]);
        }
    } else if let Some(out) = tensor.as_f16_mut() {
        for (index, slot) in out.iter_mut().enumerate() {
            let offset = index * 4;
            let value = f32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]);
            *slot = F16::from_f32(value);
        }
    } else {
        // Validado como denso antes da chamada; nada a escrever aqui.
        debug_assert_eq!(count, 0);
    }
}

/// Bytes little-endian de uma lista de tokens (`u32`).
pub(crate) fn tokens_to_bytes(tokens: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for &token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    bytes
}

/// Serializa os 16 parâmetros de operação em 64 bytes little-endian.
pub(crate) fn params_to_bytes(params: [u32; 16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(64);
    for value in params {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Identificador de formato quantizado aceito pelos shaders.
pub(crate) fn quant_format_id(dtype: lobster_core_tensor::DType) -> Option<u32> {
    use lobster_core_tensor::DType;
    match dtype {
        DType::Q8_0 => Some(0),
        DType::Q4_0 => Some(1),
        DType::Q4_K => Some(2),
        DType::Q6_K => Some(3),
        DType::Q5_K => Some(4),
        DType::IQ4_NL | DType::IQ4_XS => None,
        DType::F32 | DType::F16 => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        dense_to_f32_bytes, params_to_bytes, quant_format_id, tokens_to_bytes,
        write_dense_from_f32_bytes,
    };
    use lobster_core_tensor::{DType, F16, Shape, Tensor};

    #[test]
    fn f32_roundtrip_preserva_valores() {
        let tensor = Tensor::from_f32(Shape::new(vec![3]), vec![1.5, -2.25, 0.125]).expect("t");
        let bytes = dense_to_f32_bytes(&tensor);
        assert_eq!(bytes.len(), 12);
        let mut out = Tensor::zeros_f32(Shape::new(vec![3])).expect("out");
        write_dense_from_f32_bytes(&mut out, &bytes);
        assert_eq!(out.as_f32().expect("F32"), &[1.5, -2.25, 0.125]);
    }

    #[test]
    fn f16_e_convertido_na_entrada_e_escrito_na_saida() {
        let input = Tensor::from_f16(
            Shape::new(vec![2]),
            vec![F16::from_f32(0.5), F16::from_f32(-4.0)],
        )
        .expect("f16");
        let bytes = dense_to_f32_bytes(&input);
        let mut out = Tensor::zeros_f16(Shape::new(vec![2])).expect("out");
        write_dense_from_f32_bytes(&mut out, &bytes);
        let values = out.as_f16().expect("F16");
        assert_eq!(values[0].to_f32(), 0.5);
        assert_eq!(values[1].to_f32(), -4.0);
    }

    #[test]
    fn parametros_tokens_e_formatos_sao_serializados_em_le() {
        let mut params = [0u32; 16];
        params[0] = 0x0102_0304;
        let bytes = params_to_bytes(params);
        assert_eq!(bytes.len(), 64);
        assert_eq!(&bytes[0..4], &[0x04, 0x03, 0x02, 0x01]);
        assert_eq!(tokens_to_bytes(&[1, 256]), vec![1, 0, 0, 0, 0, 1, 0, 0]);
        assert_eq!(quant_format_id(DType::Q8_0), Some(0));
        assert_eq!(quant_format_id(DType::Q4_0), Some(1));
        assert_eq!(quant_format_id(DType::Q4_K), Some(2));
        assert_eq!(quant_format_id(DType::Q6_K), Some(3));
        assert_eq!(quant_format_id(DType::Q5_K), Some(4));
        assert_eq!(quant_format_id(DType::IQ4_XS), None);
        assert_eq!(quant_format_id(DType::F32), None);
        assert_eq!(quant_format_id(DType::F16), None);
    }
}
