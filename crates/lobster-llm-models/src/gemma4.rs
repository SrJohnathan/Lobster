//! Configuração do Gemma 4 denso com atenção local e global.

use lobster_llm_gguf::{ArrayValue, GgufFile, MetadataValue};

use crate::config::{Architecture, LlamaConfig, optional_f32, optional_u32, required_u32};
use crate::error::ModelError;

mod argmax;
mod cache;
mod device_forward;
mod math;
mod model;
mod mtp;
mod per_layer;
mod profile;
#[cfg(target_arch = "x86_64")]
mod simd;

pub use cache::Gemma4Cache;
pub use model::Gemma4Model;
pub use mtp::Gemma4MtpWorkspace;
pub use profile::{enable as profile_enable, take as profile_take};

/// Dimensões do Gemma 4 e configuração de atenção de cada bloco.
#[derive(Debug, Clone)]
pub struct Gemma4Config {
    pub(crate) summary: LlamaConfig,
    pub(crate) layers: Vec<LayerConfig>,
    pub(crate) per_layer: usize,
    pub(crate) window: usize,
    pub(crate) local_theta: f32,
    pub(crate) softcap: f32,
}

/// Dimensões e origem de KV de um bloco.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LayerConfig {
    pub(crate) head_dim: usize,
    pub(crate) ffn: usize,
    pub(crate) local: bool,
    pub(crate) kv_source: usize,
}

impl Gemma4Config {
    /// Lê a configuração de um Gemma 4 denso a partir dos metadados GGUF.
    ///
    /// Retorna erro para dimensões incompatíveis ou padrões de atenção não suportados.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, ModelError> {
        let m = gguf.metadata();
        if m.get_str("general.architecture") != Some("gemma4") {
            return Err(ModelError::InvalidConfig("arquitetura esperada: gemma4"));
        }
        let embd = required_u32(m, "gemma4.embedding_length")? as usize;
        let count = required_u32(m, "gemma4.block_count")? as usize;
        let heads = required_u32(m, "gemma4.attention.head_count")? as usize;
        let kv = required_u32(m, "gemma4.attention.head_count_kv")? as usize;
        let global_dim = required_u32(m, "gemma4.attention.key_length")? as usize;
        let local_dim = required_u32(m, "gemma4.attention.key_length_swa")? as usize;
        let per_layer = required_u32(m, "gemma4.embedding_length_per_layer_input")? as usize;
        let window = required_u32(m, "gemma4.attention.sliding_window")? as usize;
        let shared = optional_u32(m, "gemma4.attention.shared_kv_layers")?.unwrap_or(0) as usize;
        let epsilon = optional_f32(m, "gemma4.attention.layer_norm_rms_epsilon")?.unwrap_or(1e-6);
        let theta = optional_f32(m, "gemma4.rope.freq_base")?.unwrap_or(1_000_000.0);
        let local_theta = optional_f32(m, "gemma4.rope.freq_base_swa")?.unwrap_or(10_000.0);
        let softcap = optional_f32(m, "gemma4.final_logit_softcapping")?.unwrap_or(0.0);
        if embd == 0
            || count == 0
            || count > 1024
            || heads == 0
            || kv == 0
            || heads % kv != 0
            || global_dim == 0
            || local_dim == 0
            || global_dim % 2 != 0
            || local_dim % 2 != 0
            || per_layer == 0
            || window == 0
            || shared > count
            || !epsilon.is_finite()
            || epsilon <= 0.0
            || !theta.is_finite()
            || theta <= 0.0
            || !local_theta.is_finite()
            || local_theta <= 0.0
            || !softcap.is_finite()
            || softcap < 0.0
        {
            return Err(ModelError::InvalidConfig(
                "dimensões ou escalas Gemma 4 inválidas",
            ));
        }
        for (key, expected) in [
            ("gemma4.attention.value_length", global_dim),
            ("gemma4.attention.value_length_swa", local_dim),
            ("gemma4.rope.dimension_count", global_dim),
            ("gemma4.rope.dimension_count_swa", local_dim),
        ] {
            if optional_u32(m, key)?.is_some_and(|n| n as usize != expected) {
                return Err(ModelError::InvalidConfig(
                    "dimensão de atenção ou RoPE não suportada",
                ));
            }
        }
        let local = match m.get("gemma4.attention.sliding_window_pattern") {
            Some(MetadataValue::Array(ArrayValue::Bool(values))) if values.len() == count => values,
            _ => {
                return Err(ModelError::InvalidConfig(
                    "padrão de atenção Gemma 4 inválido",
                ));
            }
        };
        let ffn = layer_sizes(m.get("gemma4.feed_forward_length"), count)?;
        let owned = count - shared;
        if shared != 0
            && (owned < 2 || !local[..owned].contains(&true) || !local[..owned].contains(&false))
        {
            return Err(ModelError::InvalidConfig(
                "origens de KV compartilhado inválidas",
            ));
        }
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let kv_source = if i < owned {
                i
            } else {
                // O formato Gemma 4 reutiliza os dois últimos blocos com KV próprio.
                let source = owned - if local[i] { 2 } else { 1 };
                if local[source] != local[i] {
                    return Err(ModelError::InvalidConfig(
                        "tipo da origem de KV incompatível",
                    ));
                }
                source
            };
            layers.push(LayerConfig {
                head_dim: if local[i] { local_dim } else { global_dim },
                ffn: ffn[i],
                local: local[i],
                kv_source,
            });
        }
        let vocab = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;
        if vocab.dims().len() != 2 || vocab.dims()[0] != embd as u64 {
            return Err(ModelError::InvalidConfig("embedding Gemma 4 inválido"));
        }
        let n_vocab = usize::try_from(vocab.dims()[1])
            .map_err(|_| ModelError::InvalidConfig("vocabulário excede usize"))?;
        if n_vocab == 0 {
            return Err(ModelError::InvalidConfig("vocabulário vazio"));
        }
        Ok(Self {
            summary: LlamaConfig {
                architecture: Architecture::Gemma4,
                n_vocab,
                n_embd: embd,
                n_layers: count,
                n_heads: heads,
                n_kv_heads: kv,
                head_dim: global_dim,
                n_ffn: *ffn
                    .iter()
                    .max()
                    .ok_or(ModelError::InvalidConfig("FFN vazio"))?,
                context_length: optional_u32(m, "gemma4.context_length")?.unwrap_or(0) as usize,
                rms_epsilon: epsilon,
                rope_theta: theta,
                rope_dim: global_dim,
            },
            layers,
            per_layer,
            window,
            local_theta,
            softcap,
        })
    }

    /// Resumo das dimensões globais do modelo.
    #[must_use]
    pub fn summary(&self) -> &LlamaConfig {
        &self.summary
    }
}

// Aceita tanto FFN uniforme quanto a lista de larguras por bloco.
fn layer_sizes(value: Option<&MetadataValue>, count: usize) -> Result<Vec<usize>, ModelError> {
    let sizes = match value {
        Some(MetadataValue::U32(n)) => vec![*n as usize; count],
        Some(MetadataValue::I32(n)) if *n > 0 => vec![*n as usize; count],
        Some(MetadataValue::Array(ArrayValue::U32(ns))) if ns.len() == count => {
            ns.iter().map(|&n| n as usize).collect()
        }
        Some(MetadataValue::Array(ArrayValue::I32(ns))) if ns.len() == count => ns
            .iter()
            .map(|&n| usize::try_from(n).unwrap_or(0))
            .collect(),
        _ => return Err(ModelError::InvalidConfig("larguras FFN Gemma 4 inválidas")),
    };
    if sizes.contains(&0) {
        return Err(ModelError::InvalidConfig("largura FFN deve ser positiva"));
    }
    Ok(sizes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_per_layer_ffn_sizes() {
        let sizes = MetadataValue::Array(ArrayValue::I32(vec![4, 8]));
        assert_eq!(layer_sizes(Some(&sizes), 2).unwrap(), [4, 8]);
        assert!(layer_sizes(Some(&sizes), 3).is_err());
        let invalid = MetadataValue::Array(ArrayValue::I32(vec![4, -1]));
        assert!(layer_sizes(Some(&invalid), 2).is_err());
    }
}
