//! Carregamento dos pesos do tronco Qwen4 a partir dos shards GGUF.

use lobster_core_tensor::Tensor;
use lobster_llm_gguf::GgufSet;

use crate::error::ModelError;
use crate::weights::load_tensor;

use super::blocks::TrunkBlock;
use super::config::Qwen4Config;
use super::hc::{HcInject, HcMixer};
use super::ple::PleLayer;

/// Pesos do tronco Qwen4 já mapeados (sem cópia dos bytes quantizados).
pub(crate) struct Qwen4Weights {
    pub(crate) token_embd: Tensor,
    /// `output.weight`; quando ausente, a saída reutiliza `token_embd`.
    pub(crate) output: Option<Tensor>,
    /// Cabeça final: `output_hc_norm/down/up`, que faz o papel de norma de saída.
    pub(crate) head: HcMixer,
    /// Camada PLE do modelo, quando a configuração a declara.
    pub(crate) ple: Option<PleLayer>,
    /// Blocos do tronco (sem o bloco MTP), na ordem das camadas.
    pub(crate) blocks: Vec<TrunkBlock>,
    /// Bloco MTP (`nextn`), quando o arquivo declara um.
    pub(crate) mtp: Option<super::mtp::MtpBlock>,
}

impl Qwen4Weights {
    /// Tensores consumidos por `mat_vec`/`mat_mul` que entram na pré-carga do
    /// backend (no CPU, o repack 8×8 na carga).
    ///
    /// Inclui saída, cabeça HC, PLE, mixers, atenção e o especialista
    /// compartilhado de cada bloco; as pilhas `*_exps` ficam de fora (ver
    /// [`crate::moe::MoeLayer::push_linear_weights`]).
    pub(crate) fn linear_weights(&self) -> Vec<&Tensor> {
        let mut out = Vec::new();
        out.push(self.output.as_ref().unwrap_or(&self.token_embd));
        self.head.push_linear_weights(&mut out);
        if let Some(ple) = &self.ple {
            ple.push_linear_weights(&mut out);
        }
        for block in &self.blocks {
            block.attn_mix.push_linear_weights(&mut out);
            block.ffn_mix.push_linear_weights(&mut out);
            match &block.attn {
                super::blocks::AttentionWeights::Qsa(layer) => {
                    layer.push_linear_weights(&mut out);
                }
                super::blocks::AttentionWeights::Delta(layer) => {
                    layer.push_linear_weights(&mut out);
                }
            }
            block.ffn.push_linear_weights(&mut out);
        }
        if let Some(mtp) = &self.mtp {
            mtp.push_linear_weights(&mut out);
        }
        out
    }

    /// Carrega e valida os tensores do tronco de um [`GgufSet`].
    ///
    /// Lê `token_embd`, `output` (opcional), a cabeça `output_hc_*`, a camada
    /// PLE quando declarada e, por camada do tronco (`0..n_layers`), os dois
    /// mixers HC, a atenção (QSA ou delta net) e a FFN MoE, mais o bloco MTP
    /// (`blk.{n_layers}`) quando o arquivo o declara, lido de `mtp_set` quando
    /// informado — o formato de distribuição em que o modelo principal não
    /// traz o bloco `nextn` e ele vem num GGUF separado só com a camada MTP
    /// (ex.: `mtp-Qwen4-35B-A3B-Q4_K.gguf`). Os demais tensores e os metadados
    /// continuam vindo de `set`; as formas esperadas dos tensores do bloco são
    /// conferidas contra a configuração do modelo principal.
    ///
    /// # Errors
    ///
    /// Retorna erro se o arquivo separado for informado mas não contiver o
    /// bloco, além de tensor ausente, forma divergente, tipo não suportado ou
    /// peso inconsistente.
    pub(crate) fn load_with_mtp(
        set: &GgufSet,
        config: &Qwen4Config,
        mtp_set: Option<&GgufSet>,
    ) -> Result<Self, ModelError> {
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
        let ple = match &config.ple {
            Some(ple) => Some(PleLayer::load(set, config, ple.layer)?),
            None => None,
        };
        let mut blocks = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            blocks.push(TrunkBlock::load(set, config, layer)?);
        }
        let mtp_source = mtp_set.unwrap_or(set);
        let eh_name = format!("blk.{}.nextn.eh_proj.weight", config.n_layers);
        let mtp = if config.nextn_predict_layers == 1 && mtp_source.find_tensor(&eh_name).is_some()
        {
            Some(super::mtp::MtpBlock::load(
                mtp_source,
                config,
                config.n_layers,
            )?)
        } else if mtp_set.is_some() {
            return Err(ModelError::InvalidConfig(
                "arquivo MTP separado sem o bloco nextn do Qwen4",
            ));
        } else {
            None
        };
        Ok(Self {
            token_embd,
            output,
            head,
            ple,
            blocks,
            mtp,
        })
    }
}

// Carrega um mixer HC pelo prefixo dos tensores (`blk.N.hc_attn`, `output_hc`).
pub(crate) fn load_mixer(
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
