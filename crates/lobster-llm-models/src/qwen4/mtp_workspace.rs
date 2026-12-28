//! Buffers reutilizáveis do forward do bloco MTP.

use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;
use crate::moe::{MoeLayer, MoeScratch};

use super::config::Qwen4Config;
use super::hc::HcScratch;

/// Buffers do forward por token do bloco MTP.
///
/// Reaproveitar o workspace evita alocar as ativações e o estado MoE a cada
/// passo de rascunho.
pub struct Qwen4MtpWorkspace {
    pub(crate) residual: Vec<f32>,
    pub(crate) mixed: Vec<f32>,
    pub(crate) inject: Vec<f32>,
    pub(crate) block: Vec<f32>,
    pub(crate) hidden: Vec<f32>,
    pub(crate) e_norm: Vec<f32>,
    pub(crate) h_norm: Vec<f32>,
    pub(crate) embedding: Tensor,
    /// Entrada `[hc, 2 * n_embd]` do `eh_proj` (um fluxo por linha).
    pub(crate) eh_input: Tensor,
    /// Saída `[hc, n_embd]` do `eh_proj`.
    pub(crate) eh_output: Tensor,
    pub(crate) hc: HcScratch,
    pub(crate) moe: MoeScratch,
}

impl Qwen4MtpWorkspace {
    /// Aloca os buffers para a configuração e a camada MoE do bloco MTP.
    ///
    /// # Errors
    ///
    /// Retorna erro para dimensões inválidas ou falha de alocação.
    pub(crate) fn new(config: &Qwen4Config, ffn: &MoeLayer) -> Result<Self, ModelError> {
        let n_embd = config.n_embd;
        let hc = config.hc_count;
        let hc_dim = hc
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        let eh_cols = n_embd.checked_mul(2).ok_or(ModelError::InvalidConfig(
            "dimensão do eh_proj excede usize",
        ))?;
        Ok(Self {
            residual: vec![0.0; hc_dim],
            mixed: vec![0.0; n_embd],
            inject: vec![0.0; hc],
            block: vec![0.0; n_embd],
            hidden: vec![0.0; n_embd],
            e_norm: vec![0.0; n_embd],
            h_norm: vec![0.0; hc_dim],
            embedding: Tensor::zeros_f32(Shape::new(vec![n_embd]))?,
            eh_input: Tensor::zeros_f32(Shape::new(vec![hc, eh_cols]))?,
            eh_output: Tensor::zeros_f32(Shape::new(vec![hc, n_embd]))?,
            hc: HcScratch::new(n_embd, hc, config.hc_low_rank)?,
            moe: MoeScratch::new(ffn)?,
        })
    }

    /// Estado oculto `[n_embd]` do último passo, já passado pela cabeça MTP.
    #[must_use]
    pub fn hidden(&self) -> &[f32] {
        &self.hidden
    }

    /// Residual HC `[hc * n_embd]` do último passo, usado como entrada do
    /// próximo passo de rascunho (`h_nextn`).
    #[must_use]
    pub fn h_nextn(&self) -> &[f32] {
        &self.residual
    }
}
