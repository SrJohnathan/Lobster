//! Carregamento dos pesos Llama do GGUF para tensores do Core (F32/F16).

use lobster_core_tensor::{F16, Shape, Tensor};
use lobster_llm_gguf::{GgmlType, GgufFile};

use crate::config::LlamaConfig;
use crate::error::ModelError;

/// Pesos de um bloco transformer Llama.
pub(crate) struct LayerWeights {
    pub(crate) attn_norm: Tensor,
    pub(crate) attn_q: Tensor,
    pub(crate) attn_k: Tensor,
    pub(crate) attn_v: Tensor,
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
    /// Somente tensores F32 e F16 são aceitos neste estágio; tipos quantizados
    /// retornam [`ModelError::UnsupportedTensorType`].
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

/// Carrega um tensor GGUF F32/F16 para a forma row-major esperada.
///
/// As dimensões do GGUF estão em ordem `ne[0]` (mais contígua) primeiro; a
/// forma do Core é invertida para `[linhas, colunas]` em row-major.
fn load_tensor(gguf: &GgufFile, name: &str, expected_dims: &[usize]) -> Result<Tensor, ModelError> {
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
    let ggml_type = info.ggml_type();
    let element_size = match ggml_type {
        GgmlType::F32 => 4usize,
        GgmlType::F16 => 2usize,
        other => {
            return Err(ModelError::UnsupportedTensorType {
                name: name.to_owned(),
                ggml_type: other,
            });
        }
    };
    let expected_bytes = elements
        .checked_mul(element_size)
        .ok_or(ModelError::InvalidConfig("tamanho do tensor excede usize"))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::TensorDataLength {
            name: name.to_owned(),
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }

    match ggml_type {
        GgmlType::F32 => {
            let data: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            Ok(Tensor::from_f32(shape, data)?)
        }
        GgmlType::F16 => {
            let data: Vec<F16> = bytes
                .chunks_exact(2)
                .map(|chunk| F16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])))
                .collect();
            Ok(Tensor::from_f16(shape, data)?)
        }
        _ => unreachable!("tipo de tensor validado acima"),
    }
}
