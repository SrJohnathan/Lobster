//! Carregamento dos pesos Llama do GGUF para tensores do Core (densos ou quantizados).

use lobster_core_tensor::{DType, F16, Shape, Tensor};
use lobster_llm_gguf::{GgmlType, GgufFile};

use crate::config::LlamaConfig;
use crate::error::ModelError;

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
    /// Aceita tensores F32, F16 e os formatos quantizados Q8_0, Q4_0, Q4_K e
    /// Q6_K; outros tipos retornam [`ModelError::UnsupportedTensorType`].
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
pub(crate) fn load_tensor(
    gguf: &GgufFile,
    name: &str,
    expected_dims: &[usize],
) -> Result<Tensor, ModelError> {
    let info = gguf
        .tensor(name)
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
    let bytes = gguf.tensor_data(info)?;
    if info.ggml_type() == GgmlType::BF16 {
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
        // BF16 corresponde aos 16 bits superiores de um F32 IEEE 754.
        let values = bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect();
        return Ok(Tensor::from_f32(shape, values)?);
    }
    let dtype = match info.ggml_type() {
        GgmlType::F32 => DType::F32,
        GgmlType::F16 => DType::F16,
        GgmlType::Q8_0 => DType::Q8_0,
        GgmlType::Q4_0 => DType::Q4_0,
        GgmlType::Q4_K => DType::Q4_K,
        GgmlType::Q6_K => DType::Q6_K,
        other => {
            return Err(ModelError::UnsupportedTensorType {
                name: name.to_owned(),
                ggml_type: other,
            });
        }
    };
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

/// Carrega um vetor opcional (ex.: viés de projeção); ausente retorna `None`.
fn load_optional_vector(
    gguf: &GgufFile,
    name: &str,
    expected_len: usize,
) -> Result<Option<Tensor>, ModelError> {
    if gguf.tensor(name).is_none() {
        return Ok(None);
    }
    Ok(Some(load_tensor(gguf, name, &[expected_len])?))
}

/// Carrega um tensor quantizado validando layout e tamanho, sem copiar os
/// bytes: o tensor compartilha a faixa correspondente do mmap do GGUF.
fn load_quantized(
    gguf: &GgufFile,
    info: &lobster_llm_gguf::TensorInfo,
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
    let bytes_len = gguf.tensor_data(info)?.len();
    if bytes_len != expected_bytes {
        return Err(ModelError::TensorDataLength {
            name: name.to_owned(),
            expected: expected_bytes,
            actual: bytes_len,
        });
    }
    let (source, offset, len) = gguf.tensor_shared(info)?;
    Ok(Tensor::from_quantized_shared(
        dtype, shape, source, offset, len,
    )?)
}
