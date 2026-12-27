//! Buffers reutilizáveis do mix de hyper-connections.

use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::HcMixer;

/// Buffers reutilizáveis do mix de hyper-connections.
pub(crate) struct HcScratch {
    n_embd: usize,
    hc: usize,
    low_rank: usize,
    pub(super) xn: Tensor,
    pub(super) gate: Tensor,
    pub(super) lo: Tensor,
    pub(super) lo_down: Tensor,
    pub(super) lo_plain: Tensor,
    pub(super) inject: Tensor,
}

impl HcScratch {
    /// Aloca os buffers para as dimensões de um mixer.
    ///
    /// `lo_down` cobre a matriz combinada (`low_rank + hc` linhas); `lo_plain`
    /// cobre down separado ou cabeça (`low_rank` linhas); `inject` recebe a
    /// matriz de injeção separada (`hc` linhas).
    pub(crate) fn new(n_embd: usize, hc: usize, low_rank: usize) -> Result<Self, ModelError> {
        let hc_dim = hc
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        let down_rows = low_rank
            .checked_add(hc)
            .ok_or(ModelError::InvalidConfig("posto baixo HC excede usize"))?;
        let zeros = |len: usize| -> Result<Tensor, ModelError> {
            Ok(Tensor::zeros_f32(Shape::new(vec![len]))?)
        };
        Ok(Self {
            n_embd,
            hc,
            low_rank,
            xn: zeros(hc_dim)?,
            gate: zeros(hc_dim)?,
            lo: zeros(low_rank)?,
            lo_down: zeros(down_rows)?,
            lo_plain: zeros(low_rank)?,
            inject: zeros(hc)?,
        })
    }

    // Confere se o workspace serve para um mixer com estas dimensões.
    pub(super) fn matches(&self, mixer: &HcMixer) -> bool {
        self.n_embd == mixer.n_embd && self.hc == mixer.hc && self.low_rank == mixer.low_rank
    }
}
