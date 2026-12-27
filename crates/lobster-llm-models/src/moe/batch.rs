//! Forward MoE em lote (prefill) com agrupamento de tokens por especialista.
//!
//! O roteador e o especialista compartilhado usam `mat_mul` no lote inteiro.
//! Para os especialistas roteados, os tokens que escolheram o mesmo
//! especialista são agrupados: as linhas de entrada são reunidas em um lote
//! menor e `gate`, `up` e `down` rodam com `mat_mul`, lendo cada matriz do
//! especialista uma vez para todos os tokens do grupo. A saída de cada grupo
//! é somada de volta nas linhas dos seus tokens, ponderada pelo peso do
//! roteador. O resultado por token é o mesmo de [`MoeLayer::forward`].

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;
use crate::qwen4::profile::{Section, Timer};

use super::batch_scratch::MoeBatchScratch;
use super::layer::MoeLayer;
use super::routing::{finalize_weights, select_top_k, sigmoid, softmax_into};

// Aplica `weight` `[rows, cols]` ao lote `input` `[batch, cols]`.
fn project(
    backend: &dyn Backend,
    weight: &Tensor,
    input: &Tensor,
    batch: usize,
    rows: usize,
) -> Result<Tensor, ModelError> {
    let mut output = Tensor::zeros_f32(Shape::new(vec![batch, rows]))?;
    backend.mat_mul(weight, input, &mut output)?;
    Ok(output)
}

impl MoeLayer {
    /// Executa a camada MoE para um lote de tokens `[batch, n_embd]`.
    ///
    /// `input` e `output` têm forma `[batch, n_embd]` F32; `scratch` precisa
    /// ser compatível com esta camada e o lote (ver [`MoeBatchScratch::new`]).
    /// Cada linha da saída equivale a uma chamada de [`Self::forward`] na
    /// mesma linha da entrada, inclusive o especialista compartilhado. Erros:
    /// dimensões, workspace ou backend incompatíveis.
    pub fn forward_batch(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        output: &mut Tensor,
        scratch: &mut MoeBatchScratch,
    ) -> Result<(), ModelError> {
        let dims = input.shape().dims();
        let batch = dims.first().copied().unwrap_or(0);
        if batch == 0
            || dims != [batch, self.n_embd]
            || output.shape().dims() != [batch, self.n_embd]
        {
            return Err(ModelError::InvalidConfig(
                "entrada ou saída MoE em lote com dimensão inválida",
            ));
        }
        if !scratch.matches(self, batch) {
            return Err(ModelError::InvalidConfig(
                "workspace MoE em lote incompatível com a camada",
            ));
        }
        let x = input
            .as_f32()
            .ok_or(ModelError::InvalidConfig("entrada MoE deve ser F32"))?;
        self.route_batch(backend, input, scratch)?;
        output
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("saída MoE deve ser F32"))?
            .fill(0.0);
        self.run_experts(backend, x, output, scratch)?;
        if let Some(shared) = &self.shared {
            let _timer = Timer::start(Section::MoeShared);
            let ff = self
                .shared_ff
                .ok_or(ModelError::InvalidConfig("largura compartilhada ausente"))?;
            let gate = project(backend, &shared.gate, input, batch, ff)?;
            let up = project(backend, &shared.up, input, batch, ff)?;
            let mut act = Tensor::zeros_f32(Shape::new(vec![batch, ff]))?;
            backend.swiglu(&gate, &up, &mut act)?;
            let down = project(backend, &shared.down, &act, batch, self.n_embd)?;
            let down_data = down
                .as_f32()
                .ok_or(ModelError::InvalidConfig("saída MoE deve ser F32"))?;
            let out = output
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("saída MoE deve ser F32"))?;
            for token in 0..batch {
                let row = &x[token * self.n_embd..(token + 1) * self.n_embd];
                let gate_input: f32 = row.iter().zip(&shared.gate_inp).map(|(a, b)| a * b).sum();
                let scale = sigmoid(gate_input);
                let down_row = &down_data[token * self.n_embd..(token + 1) * self.n_embd];
                let target = &mut out[token * self.n_embd..(token + 1) * self.n_embd];
                for (slot, &value) in target.iter_mut().zip(down_row) {
                    *slot += scale * value;
                }
            }
        }
        Ok(())
    }

    // Roteia todos os tokens do lote e preenche `groups` por especialista.
    fn route_batch(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        scratch: &mut MoeBatchScratch,
    ) -> Result<(), ModelError> {
        let _timer = Timer::start(Section::MoeRouter);
        backend.mat_mul(&self.router, input, &mut scratch.logits)?;
        let logits = scratch
            .logits
            .as_f32()
            .ok_or(ModelError::InvalidConfig("logits MoE devem ser F32"))?;
        for group in &mut scratch.groups {
            group.clear();
        }
        let batch = logits.len() / self.n_expert;
        for token in 0..batch {
            let row = &logits[token * self.n_expert..(token + 1) * self.n_expert];
            softmax_into(row, &mut scratch.probs);
            select_top_k(
                &scratch.probs,
                self.n_expert_used,
                &mut scratch.order,
                &mut scratch.selected,
            );
            finalize_weights(&mut scratch.selected, self.weight_scale);
            for &(expert, weight) in &scratch.selected {
                scratch.groups[expert].push((token, weight));
            }
        }
        Ok(())
    }

    // Agrupa os tokens por especialista e roda `gate`/`up`/`down` em lote.
    fn run_experts(
        &self,
        backend: &dyn Backend,
        x: &[f32],
        output: &mut Tensor,
        scratch: &MoeBatchScratch,
    ) -> Result<(), ModelError> {
        for (expert, group) in scratch.groups.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let count = group.len();
            let mut gathered = Vec::with_capacity(count * self.n_embd);
            for &(token, _) in group {
                gathered.extend_from_slice(&x[token * self.n_embd..(token + 1) * self.n_embd]);
            }
            let gathered = Tensor::from_f32(Shape::new(vec![count, self.n_embd]), gathered)?;
            let gate_weight = self
                .gate_exps
                .expert(expert)
                .ok_or(ModelError::InvalidConfig("especialista fora da pilha"))?;
            let up_weight = self
                .up_exps
                .expert(expert)
                .ok_or(ModelError::InvalidConfig("especialista fora da pilha"))?;
            let down_weight = self
                .down_exps
                .expert(expert)
                .ok_or(ModelError::InvalidConfig("especialista fora da pilha"))?;
            let (gate, up) = {
                let _timer = Timer::start(Section::MoeGateUp);
                (
                    project(backend, gate_weight, &gathered, count, self.n_ff)?,
                    project(backend, up_weight, &gathered, count, self.n_ff)?,
                )
            };
            let mut act = Tensor::zeros_f32(Shape::new(vec![count, self.n_ff]))?;
            backend.swiglu(&gate, &up, &mut act)?;
            let down = {
                let _timer = Timer::start(Section::MoeDown);
                project(backend, down_weight, &act, count, self.n_embd)?
            };
            let down_data = down
                .as_f32()
                .ok_or(ModelError::InvalidConfig("saída MoE deve ser F32"))?;
            let out = output
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("saída MoE deve ser F32"))?;
            for (slot, &(token, weight)) in group.iter().enumerate() {
                let row = &down_data[slot * self.n_embd..(slot + 1) * self.n_embd];
                let target = &mut out[token * self.n_embd..(token + 1) * self.n_embd];
                for (dst, &value) in target.iter_mut().zip(row) {
                    *dst += weight * value;
                }
            }
        }
        Ok(())
    }
}
