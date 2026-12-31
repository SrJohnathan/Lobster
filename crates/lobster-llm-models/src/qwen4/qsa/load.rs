//! Carga e validação dos pesos da camada QSA.

use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufSet;

use super::super::config::Qwen4Config;
use super::{Indexer, IndexerWeights, QsaLayer};
use crate::error::ModelError;
use crate::weights::{load_bf16_compact, load_tensor};

impl QsaLayer {
    /// Carrega e valida os pesos de uma camada de atenção completa.
    ///
    /// `layer` precisa ser uma camada não recorrente do tronco. Lê
    /// `attn_q/k/v/output`, `attn_q_norm/k_norm` e `indexer.q_proj/k_proj/
    /// q_norm/k_norm` do `GgufSet` (os `indexer.*_proj` BF16 são compactados
    /// em F16 quando exatos). Erros: camada inválida, tensor ausente, forma
    /// divergente ou tipo não suportado.
    pub fn load(set: &GgufSet, config: &Qwen4Config, layer: usize) -> Result<Self, ModelError> {
        if layer >= config.n_layers + config.nextn_predict_layers {
            return Err(ModelError::InvalidConfig(
                "camada QSA fora do tronco do modelo",
            ));
        }
        if config.is_recurrent(layer) {
            return Err(ModelError::InvalidConfig(
                "camada QSA precisa ser de atenção completa",
            ));
        }
        let name = |suffix: &str| format!("blk.{layer}.{suffix}.weight");
        let q = load_tensor(
            set,
            &name("attn_q"),
            &[2 * config.head_dim * config.n_heads, config.n_embd],
        )?;
        let kv_rows = config.n_kv_heads * config.head_dim;
        let k = load_tensor(set, &name("attn_k"), &[kv_rows, config.n_embd])?;
        let v = load_tensor(set, &name("attn_v"), &[kv_rows, config.n_embd])?;
        let q_norm = load_tensor(set, &name("attn_q_norm"), &[config.head_dim])?.to_f32();
        let k_norm = load_tensor(set, &name("attn_k_norm"), &[config.head_dim])?.to_f32();
        let output = load_tensor(
            set,
            &name("attn_output"),
            &[config.n_embd, config.n_heads * config.head_dim],
        )?;
        let idx_dim = config.indexer_key_length;
        let indexer = IndexerWeights {
            q_proj: load_bf16_compact(
                set,
                &format!("blk.{layer}.indexer.q_proj.weight"),
                &[config.indexer_head_count * idx_dim, config.n_embd],
            )?,
            k_proj: load_bf16_compact(
                set,
                &format!("blk.{layer}.indexer.k_proj.weight"),
                &[idx_dim, config.n_embd],
            )?,
            q_norm: load_tensor(
                set,
                &format!("blk.{layer}.indexer.q_norm.weight"),
                &[idx_dim],
            )?
            .to_f32(),
            k_norm: load_tensor(
                set,
                &format!("blk.{layer}.indexer.k_norm.weight"),
                &[idx_dim],
            )?
            .to_f32(),
        };
        Self::new(layer, config, q, k, v, q_norm, k_norm, output, indexer)
    }

    /// Monta e valida uma camada QSA a partir dos tensores já carregados.
    ///
    /// `q` tem `[2 * head_dim * n_heads, n_embd]` (`[q | gate]` por cabeça);
    /// `k` e `v` têm `[n_kv_heads * head_dim, n_embd]`; `output` tem
    /// `[n_embd, n_heads * head_dim]`. Erros: camada inválida, formas
    /// incompatíveis ou normas não finitas.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        layer: usize,
        config: &Qwen4Config,
        q: lobster_core_tensor::Tensor,
        k: lobster_core_tensor::Tensor,
        v: lobster_core_tensor::Tensor,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        output: lobster_core_tensor::Tensor,
        indexer: IndexerWeights,
    ) -> Result<Self, ModelError> {
        if layer >= config.n_layers + config.nextn_predict_layers || config.is_recurrent(layer) {
            return Err(ModelError::InvalidConfig("camada QSA inválida"));
        }
        let head_dim = config.head_dim;
        let kv_rows = config.n_kv_heads * head_dim;
        if q.shape().dims() != [2 * head_dim * config.n_heads, config.n_embd]
            || k.shape().dims() != [kv_rows, config.n_embd]
            || v.shape().dims() != [kv_rows, config.n_embd]
            || output.shape().dims() != [config.n_embd, config.n_heads * head_dim]
            || q_norm.len() != head_dim
            || k_norm.len() != head_dim
            || q_norm.iter().chain(&k_norm).any(|value| !value.is_finite())
        {
            return Err(ModelError::InvalidConfig("pesos da camada QSA inválidos"));
        }
        if head_dim == 0
            || config.rope_dim == 0
            || config.rope_dim % 2 != 0
            || config.rope_dim > head_dim
        {
            return Err(ModelError::InvalidConfig("RoPE da camada QSA inválido"));
        }
        let indexer = Indexer::new(config, indexer)?;
        if indexer.kpool() != config.compress_ratio {
            return Err(ModelError::InvalidConfig(
                "indexador da camada QSA inválido",
            ));
        }
        let q_norm_tensor = Tensor::from_f32(Shape::new(vec![head_dim]), q_norm.clone())?;
        let k_norm_tensor = Tensor::from_f32(Shape::new(vec![head_dim]), k_norm.clone())?;
        Ok(Self {
            layer,
            n_embd: config.n_embd,
            n_heads: config.n_heads,
            n_kv_heads: config.n_kv_heads,
            head_dim,
            rope_dim: config.rope_dim,
            rope_sections: config.rope_sections,
            rope_theta: config.rope_theta,
            rms_epsilon: config.rms_epsilon,
            q,
            k,
            v,
            output,
            q_norm,
            k_norm,
            q_norm_tensor,
            k_norm_tensor,
            indexer,
        })
    }
}
