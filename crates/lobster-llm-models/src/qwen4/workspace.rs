//! Buffers reutilizáveis do forward completo do tronco Qwen4.

use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;
use crate::moe::{MoeLayer, MoeScratch};

use super::config::Qwen4Config;
use super::hc::HcScratch;

/// Buffers do forward de um token pelo tronco inteiro.
///
/// Os vetores são alocados uma vez e reaproveitados a cada token; o workspace
/// pode ser criado por chamada ou mantido pelo chamador (prefill em lote).
pub struct Qwen4Workspace {
    /// Esvaziado quando o PLE troca as correntes residuais por um vetor novo.
    pub(crate) residual: Vec<f32>,
    pub(crate) mixed: Vec<f32>,
    pub(crate) inject: Vec<f32>,
    pub(crate) block: Vec<f32>,
    pub(crate) hidden: Vec<f32>,
    pub(crate) embedding: Tensor,
    pub(crate) hc: HcScratch,
    /// Um workspace MoE por camada do tronco, na ordem das camadas.
    pub(crate) moe: Vec<MoeScratch>,
}

impl Qwen4Workspace {
    /// Aloca os buffers para um modelo com a configuração e as camadas MoE informadas.
    ///
    /// `moe` precisa ter uma camada por bloco do tronco, na ordem das camadas.
    ///
    /// # Errors
    ///
    /// Retorna erro para quantidade de camadas divergente, dimensões do
    /// embedding/hyper-connections inválidas ou falha de alocação.
    pub fn new<'a>(
        config: &Qwen4Config,
        moe: impl IntoIterator<Item = &'a MoeLayer>,
    ) -> Result<Self, ModelError> {
        let n_embd = config.n_embd;
        let hc_dim = config
            .hc_count
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        let mut scratch = Vec::with_capacity(config.n_layers);
        for layer in moe {
            scratch.push(MoeScratch::new(layer)?);
        }
        if scratch.len() != config.n_layers {
            return Err(ModelError::InvalidConfig(
                "workspace Qwen4 com quantidade de camadas divergente",
            ));
        }
        Ok(Self {
            residual: vec![0.0; hc_dim],
            mixed: vec![0.0; n_embd],
            inject: vec![0.0; config.hc_count],
            block: vec![0.0; n_embd],
            hidden: vec![0.0; n_embd],
            embedding: Tensor::zeros_f32(Shape::new(vec![n_embd]))?,
            hc: HcScratch::new(n_embd, config.hc_count, config.hc_low_rank)?,
            moe: scratch,
        })
    }

    /// Estado oculto `[n_embd]` do último token executado.
    ///
    /// Contém lixo antes do primeiro forward.
    #[must_use]
    pub fn hidden(&self) -> &[f32] {
        &self.hidden
    }

    /// Residual HC `[hc * n_embd]` do último token executado, antes da cabeça
    /// final do tronco (`h_nextn` lido pelo bloco MTP).
    ///
    /// Contém lixo antes do primeiro forward.
    #[must_use]
    pub fn h_nextn(&self) -> &[f32] {
        &self.residual
    }
}
