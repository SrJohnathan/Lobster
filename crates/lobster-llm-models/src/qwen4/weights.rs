//! Carregamento dos pesos do tronco Qwen4 a partir dos shards GGUF.

use lobster_core_tensor::Tensor;
use lobster_llm_gguf::GgufSet;

use crate::error::ModelError;
use crate::weights::load_tensor;

use super::config::Qwen4Config;
use super::hc::{HcInject, HcMixer};

/// Hyper-connections de uma camada: antes da atenção e antes da MoE.
pub(crate) struct HcLayerWeights {
    pub(crate) attn: HcMixer,
    pub(crate) ffn: HcMixer,
}

/// Pesos do tronco Qwen4 já mapeados (sem cópia dos bytes quantizados).
pub(crate) struct Qwen4Weights {
    pub(crate) token_embd: Tensor,
    /// `output.weight`; quando ausente, a saída reutiliza `token_embd`.
    pub(crate) output: Option<Tensor>,
    /// Cabeça final: `output_hc_norm/down/up`, que faz o papel de norma de saída.
    pub(crate) head: HcMixer,
    /// Hyper-connections das camadas do tronco (sem o bloco MTP).
    pub(crate) layers: Vec<HcLayerWeights>,
}

impl Qwen4Weights {
    /// Carrega e valida os tensores do esqueleto B1 de um [`GgufSet`].
    ///
    /// Lê `token_embd`, `output` (opcional), a cabeça `output_hc_*` e os dois
    /// mixers HC de cada camada do tronco (`0..n_layers`). Os tensores do
    /// bloco MTP e das camadas de atenção/FFN/PLE não são lidos nesta fase.
    /// Erros: tensor ausente, forma divergente, tipo não suportado ou peso
    /// inconsistente.
    pub(crate) fn load(set: &GgufSet, config: &Qwen4Config) -> Result<Self, ModelError> {
        let token_embd = load_tensor(set, "token_embd.weight", &[config.n_vocab, config.n_embd])?;
        let output = if set.find_tensor("output.weight").is_some() {
            Some(load_tensor(
                set,
                "output.weight",
                &[config.n_vocab, config.n_embd],
            )?)
        } else {
            None
        };
        let head = load_mixer(set, config, "output_hc", false)?;
        let mut layers = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            let attn = load_mixer(set, config, &format!("blk.{layer}.hc_attn"), true)?;
            let ffn = load_mixer(set, config, &format!("blk.{layer}.hc_ffn"), true)?;
            layers.push(HcLayerWeights { attn, ffn });
        }
        Ok(Self {
            token_embd,
            output,
            head,
            layers,
        })
    }
}

// Carrega um mixer HC pelo prefixo dos tensores (`blk.N.hc_attn`, `output_hc`).
fn load_mixer(
    set: &GgufSet,
    config: &Qwen4Config,
    prefix: &str,
    allow_inject: bool,
) -> Result<HcMixer, ModelError> {
    let hc = config.hc_count;
    let hc_dim = hc * config.n_embd;
    let low_rank = config.hc_low_rank;
    let norm = load_tensor(set, &format!("{prefix}_norm.weight"), &[hc_dim])?.to_f32();
    let up = load_tensor(set, &format!("{prefix}_up.weight"), &[hc_dim, low_rank])?;
    let combined_name = format!("{prefix}_down_inject.weight");
    let (down, inject) = if allow_inject && set.find_tensor(&combined_name).is_some() {
        let down = load_tensor(set, &combined_name, &[low_rank + hc, hc_dim])?;
        (down, HcInject::Combined)
    } else {
        let down = load_tensor(set, &format!("{prefix}_down.weight"), &[low_rank, hc_dim])?;
        let inject_name = format!("{prefix}_inject.weight");
        if allow_inject && set.find_tensor(&inject_name).is_some() {
            let inject = load_tensor(set, &inject_name, &[hc, hc_dim])?;
            (down, HcInject::Separate(inject))
        } else {
            (down, HcInject::Absent)
        }
    };
    HcMixer::new(
        config.n_embd,
        hc,
        low_rank,
        config.rms_epsilon,
        norm,
        down,
        inject,
        up,
    )
}
