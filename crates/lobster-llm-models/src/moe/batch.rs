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
        self.run_experts(backend, input, output, scratch)?;
        if let Some(shared) = &self.shared {
            let _timer = Timer::start(Section::MoeShared);
            let ff = self
                .shared_ff
                .ok_or(ModelError::InvalidConfig("largura compartilhada ausente"))?;
            let mut gate = Tensor::zeros_f32(Shape::new(vec![batch, ff]))?;
            let mut up = Tensor::zeros_f32(Shape::new(vec![batch, ff]))?;
            backend.mat_mul_group(
                input,
                &mut [(&shared.gate, &mut gate), (&shared.up, &mut up)],
            )?;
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
    //
    // As atribuições saem agrupadas por especialista; `mat_mul_id` quantiza a
    // entrada uma única vez e mapeia cada atribuição para a linha original do
    // token, sem gather por especialista.
    fn run_experts(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        output: &mut Tensor,
        scratch: &mut MoeBatchScratch,
    ) -> Result<(), ModelError> {
        let MoeBatchScratch {
            groups,
            row_map,
            ids,
            identity,
            gate_out,
            up_out,
            act,
            down_out,
            ..
        } = &mut *scratch;
        let total: usize = groups.iter().map(Vec::len).sum();
        if total == 0 {
            return Ok(());
        }
        if total != identity.len() {
            return Err(ModelError::InvalidConfig(
                "workspace MoE incompatível com o roteamento",
            ));
        }
        row_map.clear();
        ids.clear();
        identity.clear();
        for (expert, group) in groups.iter().enumerate() {
            for &(token, _) in group {
                let assignment = row_map.len();
                row_map.push(token);
                ids.push(expert);
                identity.push(assignment);
            }
        }
        {
            let _timer = Timer::start(Section::MoeGateUp);
            backend.mat_mul_id(
                self.gate_exps.experts(),
                input,
                row_map,
                ids,
                &mut *gate_out,
            )?;
            backend.mat_mul_id(self.up_exps.experts(), input, row_map, ids, &mut *up_out)?;
        }
        backend.swiglu(&*gate_out, &*up_out, &mut *act)?;
        {
            let _timer = Timer::start(Section::MoeDown);
            backend.mat_mul_id(
                self.down_exps.experts(),
                &*act,
                identity,
                ids,
                &mut *down_out,
            )?;
        }
        let down_data = down_out
            .as_f32()
            .ok_or(ModelError::InvalidConfig("saída MoE deve ser F32"))?;
        let out = output
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("saída MoE deve ser F32"))?;
        let mut row_index = 0usize;
        for group in groups.iter() {
            for &(token, weight) in group {
                let row = &down_data[row_index * self.n_embd..(row_index + 1) * self.n_embd];
                let target = &mut out[token * self.n_embd..(token + 1) * self.n_embd];
                for (dst, &value) in target.iter_mut().zip(row) {
                    *dst += weight * value;
                }
                row_index += 1;
            }
        }
        Ok(())
    }
}
