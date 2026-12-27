//! Buffers reutilizáveis do forward de uma camada MoE.

use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::layer::MoeLayer;

/// Buffers reutilizáveis do forward de uma camada MoE.
pub struct MoeScratch {
    n_embd: usize,
    n_expert: usize,
    n_ff: usize,
    shared_ff: Option<usize>,
    pub(super) x: Tensor,
    pub(super) logits: Tensor,
    /// Saída de `gate` por especialista escolhido, para agrupar as projeções.
    pub(super) gate_used: Vec<Tensor>,
    /// Saída de `up` por especialista escolhido.
    pub(super) up_used: Vec<Tensor>,
    /// Ativação SiLU por especialista escolhido.
    pub(super) act_used: Vec<Tensor>,
    /// Saída de `down` por especialista escolhido, para agrupar as projeções.
    pub(super) down_used: Vec<Tensor>,
    pub(super) shared: Option<SharedScratch>,
    pub(super) probs: Vec<f32>,
    pub(super) order: Vec<usize>,
    pub(super) selected: Vec<(usize, f32)>,
}

/// Buffers do especialista compartilhado quando a camada o possui.
pub(super) struct SharedScratch {
    pub(super) gate: Tensor,
    pub(super) up: Tensor,
    pub(super) act: Tensor,
    pub(super) down: Tensor,
}

// Aloca um vetor de zeros F32 com a forma informada.
fn zeros(dims: &[usize]) -> Result<Tensor, ModelError> {
    Ok(Tensor::zeros_f32(Shape::new(dims.to_vec()))?)
}

impl MoeScratch {
    /// Aloca os buffers para uma camada MoE específica.
    ///
    /// # Errors
    ///
    /// Retorna erro de alocação de tensor se a soma das dimensões estourar.
    pub fn new(layer: &MoeLayer) -> Result<Self, ModelError> {
        let shared = match layer.shared_ff() {
            Some(ff) => Some(SharedScratch {
                gate: zeros(&[ff])?,
                up: zeros(&[ff])?,
                act: zeros(&[ff])?,
                down: zeros(&[layer.n_embd()])?,
            }),
            None => None,
        };
        let used = layer.n_expert_used();
        let mut gate_used = Vec::with_capacity(used);
        let mut up_used = Vec::with_capacity(used);
        let mut act_used = Vec::with_capacity(used);
        let mut down_used = Vec::with_capacity(used);
        for _ in 0..used {
            gate_used.push(zeros(&[layer.n_ff()])?);
            up_used.push(zeros(&[layer.n_ff()])?);
            act_used.push(zeros(&[layer.n_ff()])?);
            down_used.push(zeros(&[layer.n_embd()])?);
        }
        Ok(Self {
            n_embd: layer.n_embd(),
            n_expert: layer.n_expert(),
            n_ff: layer.n_ff(),
            shared_ff: layer.shared_ff(),
            x: zeros(&[layer.n_embd()])?,
            logits: zeros(&[layer.n_expert()])?,
            gate_used,
            up_used,
            act_used,
            down_used,
            shared,
            probs: vec![0.0; layer.n_expert()],
            order: (0..layer.n_expert()).collect(),
            selected: Vec::with_capacity(layer.n_expert_used()),
        })
    }

    // Confere se as dimensões do workspace correspondem às da camada.
    pub(super) fn matches(&self, layer: &MoeLayer) -> bool {
        self.n_embd == layer.n_embd()
            && self.n_expert == layer.n_expert()
            && self.n_ff == layer.n_ff()
            && self.shared_ff == layer.shared_ff()
    }
}
