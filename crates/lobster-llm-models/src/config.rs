//! Configuração de modelos Llama/Qwen2 lida dos metadados GGUF.

use lobster_core_backend::RopeType;
use lobster_llm_gguf::{GgufFile, Metadata, MetadataValue};

use crate::error::ModelError;

/// Arquitetura suportada pela camada de modelos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// Llama: RoPE com pares consecutivos (`Normal`) e sem viés nas projeções.
    Llama,
    /// Qwen2: RoPE `Neox` e viés nas projeções Q/K/V.
    Qwen2,
    /// Gemma 4 denso, com atenção local e global.
    Gemma4,
    /// Qwen4 (`qwen4exp`): hyper-connections, QSA, delta net, PLE e MoE.
    Qwen4,
}

impl Architecture {
    /// Prefixo dos metadados/tensores no GGUF.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Gemma4 => "gemma4",
            Self::Qwen4 => "qwen4exp",
        }
    }

    /// Convenção de pareamento do RoPE da arquitetura.
    #[must_use]
    pub fn rope_type(self) -> RopeType {
        match self {
            Self::Llama => RopeType::Normal,
            Self::Qwen2 | Self::Gemma4 | Self::Qwen4 => RopeType::Neox,
        }
    }

    /// Indica se as projeções Q/K/V têm viés aditivo.
    #[must_use]
    pub fn has_qkv_bias(self) -> bool {
        matches!(self, Self::Qwen2)
    }
}

/// Dimensões e hiperparâmetros de um modelo Llama ou Qwen2.
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaConfig {
    /// Arquitetura do modelo.
    pub architecture: Architecture,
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
    /// Lê e valida a configuração de um GGUF Llama (`llama`) ou Qwen2 (`qwen2`).
    ///
    /// # Errors
    ///
    /// Retorna erro se a arquitetura não for suportada, se metadados
    /// obrigatórios faltarem ou tiverem tipo errado, ou se as dimensões forem
    /// inconsistentes.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, ModelError> {
        let metadata = gguf.metadata();
        let architecture_name = metadata
            .get_str("general.architecture")
            .ok_or(ModelError::MissingMetadata("general.architecture"))?;
        if architecture_name == "gemma4" {
            return Ok(crate::gemma4::Gemma4Config::from_gguf(gguf)?.summary);
        }
        let architecture = match architecture_name {
            "llama" => Architecture::Llama,
            "qwen2" => Architecture::Qwen2,
            other => return Err(ModelError::UnsupportedArchitecture(other.to_owned())),
        };
        let keys = Keys::new(architecture);

        let n_embd = required_u32(metadata, keys.embedding_length)? as usize;
        let n_layers = required_u32(metadata, keys.block_count)? as usize;
        let n_heads = required_u32(metadata, keys.head_count)? as usize;
        let n_kv_heads =
            optional_u32(metadata, keys.head_count_kv)?.map_or(n_heads, |value| value as usize);
        let n_ffn = required_u32(metadata, keys.feed_forward_length)? as usize;
        let context_length =
            optional_u32(metadata, keys.context_length)?.map_or(0, |value| value as usize);
        let rms_epsilon = optional_f32(metadata, keys.rms_epsilon)?.unwrap_or(1e-5);
        let rope_theta =
            optional_f32(metadata, keys.rope_freq_base)?.unwrap_or(match architecture {
                Architecture::Llama => 10_000.0,
                Architecture::Qwen2 => 1_000_000.0,
                Architecture::Gemma4 | Architecture::Qwen4 => 1_000_000.0,
            });

        if n_embd == 0 || n_layers == 0 || n_heads == 0 || n_kv_heads == 0 || n_ffn == 0 {
            return Err(ModelError::InvalidConfig(
                "dimensões do modelo devem ser maiores que zero",
            ));
        }
        let key_length = optional_u32(metadata, keys.key_length)?.map(|value| value as usize);
        let value_length = optional_u32(metadata, keys.value_length)?.map(|value| value as usize);
        if let (Some(key), Some(value)) = (key_length, value_length) {
            if key != value {
                return Err(ModelError::InvalidConfig(
                    "key_length e value_length diferentes não são suportados",
                ));
            }
        }
        let head_dim = match key_length.or(value_length) {
            Some(head_dim) => head_dim,
            None => {
                if n_embd % n_heads != 0 {
                    return Err(ModelError::InvalidConfig(
                        "embedding_length não é múltiplo de head_count",
                    ));
                }
                n_embd / n_heads
            }
        };
        if head_dim == 0 {
            return Err(ModelError::InvalidConfig(
                "head_dim deve ser maior que zero",
            ));
        }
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
        let rope_dim =
            optional_u32(metadata, keys.rope_dim)?.map_or(head_dim, |value| value as usize);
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
            architecture,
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

    /// Convenção de pareamento do RoPE da arquitetura.
    #[must_use]
    pub fn rope_type(&self) -> RopeType {
        self.architecture.rope_type()
    }

    /// Indica se as projeções Q/K/V têm viés aditivo.
    #[must_use]
    pub fn has_qkv_bias(&self) -> bool {
        self.architecture.has_qkv_bias()
    }
}

/// Chaves de metadados de uma arquitetura (todas `'static`).
struct Keys {
    embedding_length: &'static str,
    block_count: &'static str,
    head_count: &'static str,
    head_count_kv: &'static str,
    feed_forward_length: &'static str,
    context_length: &'static str,
    rms_epsilon: &'static str,
    rope_freq_base: &'static str,
    rope_dim: &'static str,
    key_length: &'static str,
    value_length: &'static str,
}

impl Keys {
    const fn new(architecture: Architecture) -> Self {
        match architecture {
            Architecture::Llama => Self {
                embedding_length: "llama.embedding_length",
                block_count: "llama.block_count",
                head_count: "llama.attention.head_count",
                head_count_kv: "llama.attention.head_count_kv",
                feed_forward_length: "llama.feed_forward_length",
                context_length: "llama.context_length",
                rms_epsilon: "llama.attention.layer_norm_rms_epsilon",
                rope_freq_base: "llama.rope.freq_base",
                rope_dim: "llama.rope.dimension_count",
                key_length: "llama.attention.key_length",
                value_length: "llama.attention.value_length",
            },
            Architecture::Qwen2 => Self {
                embedding_length: "qwen2.embedding_length",
                block_count: "qwen2.block_count",
                head_count: "qwen2.attention.head_count",
                head_count_kv: "qwen2.attention.head_count_kv",
                feed_forward_length: "qwen2.feed_forward_length",
                context_length: "qwen2.context_length",
                rms_epsilon: "qwen2.attention.layer_norm_rms_epsilon",
                rope_freq_base: "qwen2.rope.freq_base",
                rope_dim: "qwen2.rope.dimension_count",
                key_length: "qwen2.attention.key_length",
                value_length: "qwen2.attention.value_length",
            },
            Architecture::Gemma4 => Self {
                embedding_length: "gemma4.embedding_length",
                block_count: "gemma4.block_count",
                head_count: "gemma4.attention.head_count",
                head_count_kv: "gemma4.attention.head_count_kv",
                feed_forward_length: "gemma4.feed_forward_length",
                context_length: "gemma4.context_length",
                rms_epsilon: "gemma4.attention.layer_norm_rms_epsilon",
                rope_freq_base: "gemma4.rope.freq_base",
                rope_dim: "gemma4.rope.dimension_count",
                key_length: "gemma4.attention.key_length",
                value_length: "gemma4.attention.value_length",
            },
            // `qwen4exp` tem configuração própria (`Qwen4Config`); as chaves
            // abaixo existem só para manter o mapeamento completo.
            Architecture::Qwen4 => Self {
                embedding_length: "qwen4exp.embedding_length",
                block_count: "qwen4exp.block_count",
                head_count: "qwen4exp.attention.head_count",
                head_count_kv: "qwen4exp.attention.head_count_kv",
                feed_forward_length: "qwen4exp.expert_feed_forward_length",
                context_length: "qwen4exp.context_length",
                rms_epsilon: "qwen4exp.attention.layer_norm_rms_epsilon",
                rope_freq_base: "qwen4exp.rope.freq_base",
                rope_dim: "qwen4exp.rope.dimension_count",
                key_length: "qwen4exp.attention.key_length",
                value_length: "qwen4exp.attention.value_length",
            },
        }
    }
}

/// Lê um metadado `uint32`/`int32` obrigatório e não negativo.
pub(crate) fn required_u32(metadata: &Metadata, key: &'static str) -> Result<u32, ModelError> {
    optional_u32(metadata, key)?.ok_or(ModelError::MissingMetadata(key))
}

/// Lê um metadado inteiro opcional convertido para `u32`.
pub(crate) fn optional_u32(
    metadata: &Metadata,
    key: &'static str,
) -> Result<Option<u32>, ModelError> {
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
pub(crate) fn optional_f32(
    metadata: &Metadata,
    key: &'static str,
) -> Result<Option<f32>, ModelError> {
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
