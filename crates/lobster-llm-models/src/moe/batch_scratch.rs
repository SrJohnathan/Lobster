//! Buffers reutilizáveis do forward MoE em lote (prefill).

use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::layer::MoeLayer;

/// Buffers reutilizáveis do forward de uma camada MoE para `batch` tokens.
///
/// Guarda os logits do lote, os vetores de trabalho do roteamento e os buffers
/// do `mat_mul_id`; o agrupamento `groups[e]` lista `(token, peso)` dos tokens
/// que escolheram o especialista `e`, na ordem dos tokens.
pub struct MoeBatchScratch {
    n_embd: usize,
    n_expert: usize,
    n_ff: usize,
    shared_ff: Option<usize>,
    batch: usize,
    pub(super) logits: Tensor,
    pub(super) probs: Vec<f32>,
    pub(super) order: Vec<usize>,
    pub(super) selected: Vec<(usize, f32)>,
    pub(super) groups: Vec<Vec<(usize, f32)>>,
    pub(super) row_map: Vec<usize>,
    pub(super) ids: Vec<usize>,
    pub(super) identity: Vec<usize>,
    pub(super) gate_out: Tensor,
    pub(super) up_out: Tensor,
    pub(super) act: Tensor,
    pub(super) down_out: Tensor,
}

impl MoeBatchScratch {
    /// Aloca os buffers para uma camada MoE e um lote de `batch` tokens.
    ///
    /// Erros: lote zero ou falha de alocação de um dos tensores.
    pub fn new(layer: &MoeLayer, batch: usize) -> Result<Self, ModelError> {
        if batch == 0 {
            return Err(ModelError::InvalidConfig("lote MoE com tamanho zero"));
        }
        let n_expert = layer.n_expert();
        let n_embd = layer.n_embd();
        let n_ff = layer.n_ff();
        let total = batch
            .checked_mul(layer.n_expert_used())
            .ok_or(ModelError::InvalidConfig("atribuições MoE excedem usize"))?;
        Ok(Self {
            n_embd,
            n_expert,
            n_ff,
            shared_ff: layer.shared_ff(),
            batch,
            logits: Tensor::zeros_f32(Shape::new(vec![batch, n_expert]))?,
            probs: vec![0.0; n_expert],
            order: (0..n_expert).collect(),
            selected: Vec::with_capacity(layer.n_expert_used()),
            groups: vec![Vec::new(); n_expert],
            row_map: Vec::with_capacity(total),
            ids: Vec::with_capacity(total),
            identity: vec![0; total],
            gate_out: Tensor::zeros_f32(Shape::new(vec![total, n_ff]))?,
            up_out: Tensor::zeros_f32(Shape::new(vec![total, n_ff]))?,
            act: Tensor::zeros_f32(Shape::new(vec![total, n_ff]))?,
            down_out: Tensor::zeros_f32(Shape::new(vec![total, n_embd]))?,
        })
    }

    // Confere se o workspace serve para a camada e o tamanho de lote.
    pub(crate) fn matches(&self, layer: &MoeLayer, batch: usize) -> bool {
        self.n_embd == layer.n_embd()
            && self.n_expert == layer.n_expert()
            && self.n_ff == layer.n_ff()
            && self.shared_ff == layer.shared_ff()
            && self.batch == batch
    }
}
