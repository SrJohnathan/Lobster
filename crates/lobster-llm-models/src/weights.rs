//! Carregamento dos pesos Llama do GGUF para tensores do Core (densos ou quantizados).

use lobster_core_tensor::{DType, F16, Shape, Tensor};
use lobster_llm_gguf::{GgmlType, GgufError, GgufFile, GgufSet, SharedSource, TensorInfo};

use crate::config::LlamaConfig;
use crate::error::ModelError;

/// Fonte de tensores GGUF: um arquivo único ou um conjunto de shards.
pub(crate) trait TensorSource {
    /// Informação do tensor pelo nome.
    fn tensor_info(&self, name: &str) -> Option<&TensorInfo>;
    /// Bytes dos dados do tensor dentro da seção mapeada.
    fn tensor_bytes<'a>(&'a self, name: &str, info: &TensorInfo) -> Result<&'a [u8], GgufError>;
    /// Fonte compartilhada e faixa absoluta dos dados do tensor.
    fn tensor_shared_source(
        &self,
        name: &str,
        info: &TensorInfo,
    ) -> Result<(SharedSource, usize, usize), GgufError>;
}

impl TensorSource for GgufFile {
    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor(name)
    }

    fn tensor_bytes<'a>(&'a self, _name: &str, info: &TensorInfo) -> Result<&'a [u8], GgufError> {
        self.tensor_data(info)
    }

    fn tensor_shared_source(
        &self,
        _name: &str,
        info: &TensorInfo,
    ) -> Result<(SharedSource, usize, usize), GgufError> {
        self.tensor_shared(info)
    }
}

impl TensorSource for GgufSet {
    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.find_tensor(name).map(|(_, info)| info)
    }

    fn tensor_bytes<'a>(&'a self, name: &str, _info: &TensorInfo) -> Result<&'a [u8], GgufError> {
        self.tensor_data(name)
    }

    fn tensor_shared_source(
        &self,
        name: &str,
        _info: &TensorInfo,
    ) -> Result<(SharedSource, usize, usize), GgufError> {
        self.tensor_shared(name)
    }
}

/// Pesos de um bloco transformer Llama.
pub(crate) struct LayerWeights {
    pub(crate) attn_norm: Tensor,
    pub(crate) attn_q: Tensor,
    pub(crate) attn_k: Tensor,
    pub(crate) attn_v: Tensor,
    pub(crate) attn_q_bias: Option<Tensor>,
    pub(crate) attn_k_bias: Option<Tensor>,
    pub(crate) attn_v_bias: Option<Tensor>,
    pub(crate) attn_output: Tensor,
    pub(crate) ffn_norm: Tensor,
    pub(crate) ffn_gate: Tensor,
    pub(crate) ffn_up: Tensor,
    pub(crate) ffn_down: Tensor,
}

/// Todos os pesos de um modelo Llama já convertidos para tensores do Core.
pub(crate) struct LlamaWeights {
    pub(crate) token_embd: Tensor,
    pub(crate) output_norm: Tensor,
    /// `output.weight`; quando ausente, a saída reutiliza `token_embd.weight`.
    pub(crate) output: Option<Tensor>,
    pub(crate) layers: Vec<LayerWeights>,
}

impl LlamaWeights {
    /// Carrega e valida todos os tensores obrigatórios do modelo.
    ///
    /// Aceita tensores F32, F16 e os formatos quantizados Q8_0, Q4_0, Q4_K,
    /// Q5_K, Q6_K, IQ4_NL e IQ4_XS; outros tipos retornam
    /// [`ModelError::UnsupportedTensorType`].
    pub(crate) fn load(gguf: &GgufFile, config: &LlamaConfig) -> Result<Self, ModelError> {
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;

        let token_embd = load_tensor(gguf, "token_embd.weight", &[config.n_vocab, config.n_embd])?;
        let output_norm = load_tensor(gguf, "output_norm.weight", &[config.n_embd])?;
        let output = match gguf.tensor("output.weight") {
            Some(_) => Some(load_tensor(
                gguf,
                "output.weight",
                &[config.n_vocab, config.n_embd],
            )?),
            None => None,
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for index in 0..config.n_layers {
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            layers.push(LayerWeights {
                attn_norm: load_tensor(gguf, &name("attn_norm.weight"), &[config.n_embd])?,
                attn_q: load_tensor(gguf, &name("attn_q.weight"), &[q_dim, config.n_embd])?,
                attn_k: load_tensor(gguf, &name("attn_k.weight"), &[kv_dim, config.n_embd])?,
                attn_v: load_tensor(gguf, &name("attn_v.weight"), &[kv_dim, config.n_embd])?,
                attn_q_bias: load_optional_vector(gguf, &name("attn_q.bias"), q_dim)?,
                attn_k_bias: load_optional_vector(gguf, &name("attn_k.bias"), kv_dim)?,
                attn_v_bias: load_optional_vector(gguf, &name("attn_v.bias"), kv_dim)?,
                attn_output: load_tensor(
                    gguf,
                    &name("attn_output.weight"),
                    &[config.n_embd, q_dim],
                )?,
                ffn_norm: load_tensor(gguf, &name("ffn_norm.weight"), &[config.n_embd])?,
                ffn_gate: load_tensor(
                    gguf,
                    &name("ffn_gate.weight"),
                    &[config.n_ffn, config.n_embd],
                )?,
                ffn_up: load_tensor(gguf, &name("ffn_up.weight"), &[config.n_ffn, config.n_embd])?,
                ffn_down: load_tensor(
                    gguf,
                    &name("ffn_down.weight"),
                    &[config.n_embd, config.n_ffn],
                )?,
            });
        }

        Ok(Self {
            token_embd,
            output_norm,
            output,
            layers,
        })
    }
}

/// Carrega um tensor GGUF suportado para a forma row-major esperada.
///
/// As dimensões do GGUF estão em ordem `ne[0]` (mais contígua) primeiro; a
/// forma do Core é invertida para `[linhas, colunas]` em row-major. Tensores
/// quantizados são validados como matrizes com colunas múltiplas do bloco e
/// copiados em bytes, sem dequantização antecipada.
// Valida nome, forma e devolve os metadados e bytes crus de um tensor.
fn tensor_parts<'a, S: TensorSource + ?Sized>(
    gguf: &'a S,
    name: &str,
    expected_dims: &[usize],
) -> Result<(&'a TensorInfo, Shape, usize, &'a [u8]), ModelError> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
    let mut actual_dims = Vec::with_capacity(info.dims().len());
    for &dim in info.dims().iter().rev() {
        let value = usize::try_from(dim)
            .map_err(|_| ModelError::InvalidConfig("dimensão do tensor não cabe em usize"))?;
        actual_dims.push(value);
    }
    if actual_dims != expected_dims {
        return Err(ModelError::TensorShapeMismatch {
            name: name.to_owned(),
            expected: expected_dims.to_vec(),
            actual: actual_dims,
        });
    }
    let shape = Shape::new(expected_dims.to_vec());
    let elements = shape.element_count()?;
    let bytes = gguf.tensor_bytes(name, info)?;
    Ok((info, shape, elements, bytes))
}

// Verifica a quantidade de bytes de um tensor BF16.
fn check_bf16_length(name: &str, elements: usize, bytes: &[u8]) -> Result<(), ModelError> {
    let expected = elements
        .checked_mul(2)
        .ok_or(ModelError::InvalidConfig("tamanho BF16 excede usize"))?;
    if bytes.len() != expected {
        return Err(ModelError::TensorDataLength {
            name: name.to_owned(),
            expected,
            actual: bytes.len(),
        });
    }
    Ok(())
}

// Converte BF16 para F16 quando todos os valores são finitos e cabem na faixa
// F16. Valores normais são exatos (BF16 tem 7 bits de mantissa, F16 tem 10);
// apenas subnormais abaixo de 2^-14 arredondam com erro absoluto <= 3e-8.
// Infinitos, NaN ou valores acima de 65504 retornam `None` para manter F32.
fn bf16_to_f16(bytes: &[u8]) -> Option<Vec<F16>> {
    bytes
        .chunks_exact(2)
        .map(|chunk| {
            let raw = u16::from_le_bytes([chunk[0], chunk[1]]);
            let value = f32::from_bits(u32::from(raw) << 16);
            (value.is_finite() && value.abs() <= 65_504.0).then(|| F16::from_f32(value))
        })
        .collect()
}

/// Converte o tipo GGML de um tensor para [`DType`] quando suportado.
///
/// Retorna `None` para tipos ainda não suportados pelo motor (por exemplo,
/// BF16 na leitura genérica) e para tipos desconhecidos.
pub(crate) fn ggml_dtype(ggml_type: GgmlType) -> Option<DType> {
    Some(match ggml_type {
        GgmlType::F32 => DType::F32,
        GgmlType::F16 => DType::F16,
        GgmlType::Q8_0 => DType::Q8_0,
        GgmlType::Q4_0 => DType::Q4_0,
        GgmlType::Q4_K => DType::Q4_K,
        GgmlType::Q5_K => DType::Q5_K,
        GgmlType::Q6_K => DType::Q6_K,
        GgmlType::IQ4_NL => DType::IQ4_NL,
        GgmlType::IQ4_XS => DType::IQ4_XS,
        _ => return None,
    })
}

/// Carrega um tensor GGUF suportado para a forma row-major esperada em
/// qualquer [`TensorSource`] (arquivo único ou conjunto de shards).
pub(crate) fn load_tensor<S: TensorSource + ?Sized>(
    gguf: &S,
    name: &str,
    expected_dims: &[usize],
) -> Result<Tensor, ModelError> {
    let (info, shape, elements, bytes) = tensor_parts(gguf, name, expected_dims)?;
    if info.ggml_type() == GgmlType::BF16 {
        check_bf16_length(name, elements, bytes)?;
        // BF16 corresponde aos 16 bits superiores de um F32 IEEE 754.
        let values = bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect();
        return Ok(Tensor::from_f32(shape, values)?);
    }
    let dtype = ggml_dtype(info.ggml_type()).ok_or_else(|| ModelError::UnsupportedTensorType {
        name: name.to_owned(),
        ggml_type: info.ggml_type(),
    })?;
    if dtype.is_quantized() {
        return load_quantized(gguf, info, name, dtype, shape, elements);
    }

    let expected_bytes = elements
        .checked_mul(dtype.block_bytes())
        .ok_or(ModelError::InvalidConfig("tamanho do tensor excede usize"))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::TensorDataLength {
            name: name.to_owned(),
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }

    match dtype {
        DType::F32 => {
            let data: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            Ok(Tensor::from_f32(shape, data)?)
        }
        DType::F16 => {
            let data: Vec<F16> = bytes
                .chunks_exact(2)
                .map(|chunk| F16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])))
                .collect();
            Ok(Tensor::from_f16(shape, data)?)
        }
        _ => unreachable!("tipo quantizado tratado acima"),
    }
}

/// Carrega um tensor BF16 preferindo armazenamento compacto F16.
///
/// Entradas relevantes: nome e dimensões esperadas. Valores BF16 finitos
/// dentro da faixa F16 são guardados em F16 (metade dos bytes lidos no decode);
/// valores normais permanecem exatos e subnormais erram no máximo 3e-8.
/// Valores não finitos ou acima de 65504 permanecem F32. Tensores de outros
/// tipos são delegados a [`load_tensor`]. Erros: tensor ausente, forma ou
/// tamanho inválido.
pub(crate) fn load_bf16_compact<S: TensorSource + ?Sized>(
    gguf: &S,
    name: &str,
    expected_dims: &[usize],
) -> Result<Tensor, ModelError> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
    if info.ggml_type() != GgmlType::BF16 {
        return load_tensor(gguf, name, expected_dims);
    }
    let (_info, shape, elements, bytes) = tensor_parts(gguf, name, expected_dims)?;
    check_bf16_length(name, elements, bytes)?;
    if let Some(data) = bf16_to_f16(bytes) {
        return Ok(Tensor::from_f16(shape, data)?);
    }
    let values = bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect();
    Ok(Tensor::from_f32(shape, values)?)
}

// Tolerância absoluta aceita ao compactar F32 em F16: subnormais F16 (abaixo
// de 2^-14) arredondam com erro <= 2^-25; valores normais precisam ser
// exatos, o que rejeita F32 genéricos e preserva a correção bit a bit.
const F32_F16_TOLERANCE: f32 = 1.0 / 33_554_432.0;

// Converte F32 para F16 quando todos os valores são finitos, cabem na faixa
// F16 e o arredondamento não ultrapassa a tolerância; caso contrário `None`.
fn f32_to_f16_lossless(bytes: &[u8]) -> Option<Vec<F16>> {
    bytes
        .chunks_exact(4)
        .map(|chunk| {
            let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !value.is_finite() || value.abs() > 65_504.0 {
                return None;
            }
            let half = F16::from_f32(value);
            let error = (half.to_f32() - value).abs();
            (error <= F32_F16_TOLERANCE).then_some(half)
        })
        .collect()
}

/// Carrega um tensor F32 preferindo armazenamento compacto F16.
///
/// Tensores F32 cujos valores são todos finitos, cabem na faixa F16 e o
/// arredondamento F16 não ultrapassa 2^-25 em módulo são guardados em F16
/// (metade dos bytes lidos no decode). Isso cobre pesos originalmente BF16
/// gravados como F32, mantendo o resultado idêntico exceto por subnormais
/// F16. Qualquer outro tensor F32 permanece F32. Tensores de outros tipos
/// são delegados a [`load_tensor`]. Erros: tensor ausente, forma ou tamanho
/// inválido.
pub(crate) fn load_f32_compact<S: TensorSource + ?Sized>(
    gguf: &S,
    name: &str,
    expected_dims: &[usize],
) -> Result<Tensor, ModelError> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
    if info.ggml_type() != GgmlType::F32 {
        return load_tensor(gguf, name, expected_dims);
    }
    let (_info, shape, elements, bytes) = tensor_parts(gguf, name, expected_dims)?;
    let expected = elements
        .checked_mul(4)
        .ok_or(ModelError::InvalidConfig("tamanho F32 excede usize"))?;
    if bytes.len() != expected {
        return Err(ModelError::TensorDataLength {
            name: name.to_owned(),
            expected,
            actual: bytes.len(),
        });
    }
    if let Some(data) = f32_to_f16_lossless(bytes) {
        return Ok(Tensor::from_f16(shape, data)?);
    }
    load_tensor(gguf, name, expected_dims)
}

/// Carrega um vetor opcional (ex.: viés de projeção); ausente retorna `None`.
fn load_optional_vector<S: TensorSource + ?Sized>(
    gguf: &S,
    name: &str,
    expected_len: usize,
) -> Result<Option<Tensor>, ModelError> {
    if gguf.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(load_tensor(gguf, name, &[expected_len])?))
}

/// Carrega um tensor quantizado validando layout e tamanho, sem copiar os
/// bytes: o tensor compartilha a faixa correspondente do mmap do GGUF.
fn load_quantized<S: TensorSource + ?Sized>(
    gguf: &S,
    info: &TensorInfo,
    name: &str,
    dtype: DType,
    shape: Shape,
    elements: usize,
) -> Result<Tensor, ModelError> {
    let dims = shape.dims();
    if dims.len() != 2 || dims[1] % dtype.block_values() != 0 {
        return Err(ModelError::QuantizedTensorLayout {
            name: name.to_owned(),
            dtype,
        });
    }
    let expected_bytes = (elements / dtype.block_values())
        .checked_mul(dtype.block_bytes())
        .ok_or(ModelError::InvalidConfig("tamanho do tensor excede usize"))?;
    let bytes_len = gguf.tensor_bytes(name, info)?.len();
    if bytes_len != expected_bytes {
        return Err(ModelError::TensorDataLength {
            name: name.to_owned(),
            expected: expected_bytes,
            actual: bytes_len,
        });
    }
    let (source, offset, len) = gguf.tensor_shared_source(name, info)?;
    Ok(Tensor::from_quantized_shared(
        dtype, shape, source, offset, len,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Codifica valores F32 nos 16 bits superiores (BF16 truncado).
    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn bf16_compacta_em_f16_na_faixa() {
        let values = [0.0f32, -0.0, 0.5, -0.25, 65280.0, 1.0 / 128.0];
        let bytes = bf16_bytes(&values);
        let data = bf16_to_f16(&bytes).expect("valores exatos em F16");
        for (stored, original) in data.iter().zip(values) {
            assert_eq!(stored.to_f32().to_bits(), original.to_bits());
        }
        // Subnormal minúsculo sob F16 vira zero com erro absoluto desprezível.
        let tiny = bf16_to_f16(&bf16_bytes(&[1.0e-20])).expect("subnormal");
        assert!(tiny[0].to_f32().abs() < 1e-7);
    }

    #[test]
    fn bf16_permanece_f32_fora_da_faixa_f16() {
        for value in [100_000.0f32, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(bf16_to_f16(&bf16_bytes(&[value])).is_none());
        }
    }

    // Codifica valores F32 little-endian (4 bytes cada).
    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn f32_compacta_em_f16_quando_exato_ou_subnormal() {
        // Valores BF16-exatos (caso real de inp_gate/proj) permanecem exatos;
        // construídos via bits para evitar literais de precisão excessiva.
        let values = [
            f32::from_bits(0x3A89_0000),
            f32::from_bits(0xB7E5_0000),
            f32::from_bits(0x3DCD_0000),
            f32::from_bits(0xBDF7_0000),
            0.5f32,
            -0.25,
        ];
        let data = f32_to_f16_lossless(&f32_bytes(&values)).expect("valores exatos em F16");
        for (stored, original) in data.iter().zip(values) {
            assert_eq!(stored.to_f32().to_bits(), original.to_bits());
        }
        // Subnormal F16 arredonda com erro <= 2^-25 e ainda é aceito.
        let tiny = f32_to_f16_lossless(&f32_bytes(&[1.0e-8])).expect("subnormal aceito");
        assert!((tiny[0].to_f32() - 1.0e-8).abs() <= F32_F16_TOLERANCE);
    }

    #[test]
    fn f32_generico_permanece_f32() {
        // 0.1 não é representável em F16 (erro > 2^-25): mantém F32.
        assert!(f32_to_f16_lossless(&f32_bytes(&[0.1f32])).is_none());
        // Fora da faixa F16 ou não finitos também permanecem F32.
        for value in [70_000.0f32, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(f32_to_f16_lossless(&f32_bytes(&[value])).is_none());
        }
    }
}
