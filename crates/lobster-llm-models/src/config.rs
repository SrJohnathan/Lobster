//! Configuração da arquitetura Llama lida dos metadados GGUF.

use lobster_llm_gguf::{GgufFile, Metadata, MetadataValue};

use crate::error::ModelError;

/// Dimensões e hiperparâmetros de um modelo Llama.
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaConfig {
    /// Tamanho do vocabulário (dimensão externa de `token_embd.weight`).
    pub n_vocab: usize,
    /// Dimensão do embedding e das ativações residuais.
    pub n_embd: usize,
    /// Quantidade de blocos transformer.
    pub n_layers: usize,
    /// Quantidade de cabeças de atenção da query.
    pub n_heads: usize,
    /// Quantidade de cabeças de chave/valor (GQA/MQA).
    pub n_kv_heads: usize,
    /// Dimensão de cada cabeça (`n_embd / n_heads`).
    pub head_dim: usize,
    /// Dimensão da camada feed-forward.
    pub n_ffn: usize,
    /// Tamanho máximo de contexto declarado no modelo (0 se ausente).
    pub context_length: usize,
    /// Epsilon do RMSNorm.
    pub rms_epsilon: f32,
    /// Base de frequência do RoPE.
    pub rope_theta: f32,
    /// Quantidade de dimensões rotacionadas pelo RoPE.
    pub rope_dim: usize,
}

impl LlamaConfig {
    /// Lê e valida a configuração de um arquivo GGUF com `general.architecture = "llama"`.
    ///
    /// # Errors
    ///
    /// Retorna erro se a arquitetura não for `llama`, se metadados obrigatórios
    /// faltarem ou tiverem tipo errado, ou se as dimensões forem inconsistentes.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, ModelError> {
        let metadata = gguf.metadata();
        let architecture = metadata
            .get_str("general.architecture")
            .ok_or(ModelError::MissingMetadata("general.architecture"))?;
        if architecture != "llama" {
            return Err(ModelError::UnsupportedArchitecture(architecture.to_owned()));
        }

        let n_embd = required_u32(metadata, "llama.embedding_length")? as usize;
        let n_layers = required_u32(metadata, "llama.block_count")? as usize;
        let n_heads = required_u32(metadata, "llama.attention.head_count")? as usize;
        let n_kv_heads = optional_u32(metadata, "llama.attention.head_count_kv")?
            .map_or(n_heads, |value| value as usize);
        let n_ffn = required_u32(metadata, "llama.feed_forward_length")? as usize;
        let context_length =
            optional_u32(metadata, "llama.context_length")?.map_or(0, |value| value as usize);
        let rms_epsilon =
            optional_f32(metadata, "llama.attention.layer_norm_rms_epsilon")?.unwrap_or(1e-5);
        let rope_theta = optional_f32(metadata, "llama.rope.freq_base")?.unwrap_or(10_000.0);

        if n_embd == 0 || n_layers == 0 || n_heads == 0 || n_kv_heads == 0 || n_ffn == 0 {
            return Err(ModelError::InvalidConfig(
                "dimensões do modelo devem ser maiores que zero",
            ));
        }
        if n_embd % n_heads != 0 {
            return Err(ModelError::InvalidConfig(
                "embedding_length não é múltiplo de head_count",
            ));
        }
        let head_dim = n_embd / n_heads;
        if n_heads % n_kv_heads != 0 {
            return Err(ModelError::InvalidConfig(
                "head_count não é múltiplo de head_count_kv",
            ));
        }
        if !rms_epsilon.is_finite() || rms_epsilon <= 0.0 {
            return Err(ModelError::InvalidConfig("epsilon do RMSNorm inválido"));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(ModelError::InvalidConfig("freq_base do RoPE inválido"));
        }
        let rope_dim = optional_u32(metadata, "llama.rope.dimension_count")?
            .map_or(head_dim, |value| value as usize);
        if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim {
            return Err(ModelError::InvalidConfig("rope.dimension_count inválido"));
        }

        let token_embd = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".to_owned()))?;
        let dims = token_embd.dims();
        if dims.len() != 2 {
            return Err(ModelError::InvalidConfig(
                "token_embd.weight deve ter 2 dimensões",
            ));
        }
        let n_vocab = usize::try_from(dims[1])
            .map_err(|_| ModelError::InvalidConfig("vocabulário não cabe em usize"))?;
        if n_vocab == 0 {
            return Err(ModelError::InvalidConfig("vocabulário vazio"));
        }

        Ok(Self {
            n_vocab,
            n_embd,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            n_ffn,
            context_length,
            rms_epsilon,
            rope_theta,
            rope_dim,
        })
    }
}

/// Lê um metadado `uint32`/`int32` obrigatório e não negativo.
fn required_u32(metadata: &Metadata, key: &'static str) -> Result<u32, ModelError> {
    optional_u32(metadata, key)?.ok_or(ModelError::MissingMetadata(key))
}

/// Lê um metadado inteiro opcional convertido para `u32`.
fn optional_u32(metadata: &Metadata, key: &'static str) -> Result<Option<u32>, ModelError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::U32(value)) => Ok(Some(*value)),
        Some(MetadataValue::I32(value)) => u32::try_from(*value)
            .map(Some)
            .map_err(|_| ModelError::InvalidConfig("valor inteiro negativo")),
        Some(_) => Err(ModelError::InvalidMetadataType {
            key,
            expected: "uint32",
        }),
    }
}

/// Lê um metadado de ponto flutuante opcional (`float32` ou `float64`).
fn optional_f32(metadata: &Metadata, key: &'static str) -> Result<Option<f32>, ModelError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::F32(value)) => Ok(Some(*value)),
        Some(MetadataValue::F64(value)) => Ok(Some(*value as f32)),
        Some(_) => Err(ModelError::InvalidMetadataType {
            key,
            expected: "float32",
        }),
    }
}
