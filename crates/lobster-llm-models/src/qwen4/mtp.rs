//! Pesos do bloco MTP (`nextn`) do Qwen4.
//!
//! O bloco MTP é um bloco completo (QSA + MoE + hyper-connections) seguido por
//! `eh_proj`, `enorm`, `hnorm` e a cabeça HC própria. Nesta fase os pesos são
//! carregados e validados; a geração especulativa fica para a integração no
//! runtime.

use lobster_core_tensor::Tensor;
use lobster_llm_gguf::GgufSet;

use crate::error::ModelError;
use crate::weights::load_tensor;

use super::blocks::TrunkBlock;
use super::config::Qwen4Config;
use super::hc::HcMixer;
use super::weights::load_mixer;

/// Pesos completos do bloco MTP.
pub(crate) struct MtpBlock {
    /// Bloco de atenção completa + MoE + mixers.
    pub(crate) block: TrunkBlock,
    /// Projeção `[n_embd, 2 * n_embd]` que combina embedding e residual.
    pub(crate) eh_proj: Tensor,
    /// Gama da RMSNorm do embedding `[n_embd]`.
    pub(crate) enorm: Vec<f32>,
    /// Gama da RMSNorm do residual HC `[hc * n_embd]`.
    pub(crate) hnorm: Vec<f32>,
    /// Cabeça HC própria do MTP (`blk.N.nextn.hc_head_*`).
    pub(crate) hc_head: HcMixer,
}

impl MtpBlock {
    /// Carrega e valida o bloco MTP da camada `layer` (`n_layers` no Qwen4).
    ///
    /// # Errors
    ///
    /// Retorna erro se a configuração não declarar MTP, se a camada não for a
    /// esperada ou se algum tensor estiver ausente/inválido.
    pub(crate) fn load(
        set: &GgufSet,
        config: &Qwen4Config,
        layer: usize,
    ) -> Result<Self, ModelError> {
        if config.nextn_predict_layers == 0 || layer != config.n_layers {
            return Err(ModelError::InvalidConfig(
                "bloco MTP fora da configuração Qwen4",
            ));
        }
        let block = TrunkBlock::load(set, config, layer)?;
        let eh_proj = load_tensor(
            set,
            &format!("blk.{layer}.nextn.eh_proj.weight"),
            &[config.n_embd, 2 * config.n_embd],
        )?;
        let enorm = load_tensor(
            set,
            &format!("blk.{layer}.nextn.enorm.weight"),
            &[config.n_embd],
        )?
        .to_f32();
        let hc_dim = config
            .hc_count
            .checked_mul(config.n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        let hnorm =
            load_tensor(set, &format!("blk.{layer}.nextn.hnorm.weight"), &[hc_dim])?.to_f32();
        if enorm.iter().chain(&hnorm).any(|value| !value.is_finite()) {
            return Err(ModelError::InvalidConfig("normas MTP inválidas"));
        }
        let hc_head = load_mixer(set, config, &format!("blk.{layer}.nextn.hc_head"), false)?;
        Ok(Self {
            block,
            eh_proj,
            enorm,
            hnorm,
            hc_head,
        })
    }

    /// Acrescenta as matrizes lineares do bloco MTP à lista de pesos
    /// pré-carregados na carga.
    pub(crate) fn push_linear_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        out.push(&self.eh_proj);
        self.block.attn_mix.push_linear_weights(out);
        self.block.ffn_mix.push_linear_weights(out);
        match &self.block.attn {
            super::blocks::AttentionWeights::Qsa(layer) => {
                layer.push_linear_weights(out);
            }
            super::blocks::AttentionWeights::Delta(layer) => {
                layer.push_linear_weights(out);
            }
        }
        self.block.ffn.push_linear_weights(out);
        self.hc_head.push_linear_weights(out);
    }
}
