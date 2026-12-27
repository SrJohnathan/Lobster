//! Projeções em lote da atenção linear (delta net) para prefill.
//!
//! `qkv`/`z`, `beta`/`alpha` e a projeção de saída viram `mat_mul` sobre o
//! lote inteiro; conv causal, normas, recorrência e norma com gate continuam
//! por token, na ordem do lote, porque dependem do estado anterior.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::super::delta_cache::DeltaCache;
use super::{BetaAlphaWeights, DeltaNetLayer, QkvzWeights};

// Cria um tensor F32 `[rows, cols]` a partir dos valores em ordem de linha.
fn dense(rows: usize, cols: usize, values: Vec<f32>) -> Result<Tensor, ModelError> {
    Ok(Tensor::from_f32(Shape::new(vec![rows, cols]), values)?)
}

// Aplica uma projeção `[rows, n_embd]` ao lote `[n_tokens, n_embd]`.
fn project(
    backend: &dyn Backend,
    weight: &Tensor,
    input: &Tensor,
    n_tokens: usize,
    rows: usize,
) -> Result<Vec<f32>, ModelError> {
    let mut output = Tensor::zeros_f32(Shape::new(vec![n_tokens, rows]))?;
    backend.mat_mul(weight, input, &mut output)?;
    let data = output
        .as_f32()
        .ok_or(ModelError::InvalidConfig("projeção delta net deve ser F32"))?;
    Ok(data.to_vec())
}

impl DeltaNetLayer {
    /// Processa `n_tokens` tokens em lote, com projeções `mat_mul` no lote.
    ///
    /// `tokens` tem `n_tokens * n_embd` valores F32 em ordem; o resultado tem
    /// a mesma forma e equivale a repetir o passo por token atualizando o
    /// histórico da conv e o estado recorrente a cada token. Erros: erro do
    /// backend ou de alocação.
    pub(super) fn forward_batch_impl(
        &self,
        backend: &dyn Backend,
        tokens: &[f32],
        n_tokens: usize,
        layer_cache: &mut DeltaCache,
    ) -> Result<Vec<f32>, ModelError> {
        let input = dense(n_tokens, self.n_embd, tokens.to_vec())?;
        let (qkv, z) = self.project_qkvz(backend, &input, n_tokens)?;
        let (beta_raw, alpha_raw) = self.project_beta_alpha(backend, &input, n_tokens)?;
        let mut gated = vec![0.0f32; n_tokens * self.value_dim];
        {
            let (history, state) = layer_cache.parts_mut();
            for token in 0..n_tokens {
                let qkv_row = &qkv[token * self.channels..(token + 1) * self.channels];
                let z_row = &z[token * self.value_dim..(token + 1) * self.value_dim];
                let beta_row = &beta_raw[token * self.n_v_heads..(token + 1) * self.n_v_heads];
                let alpha_row = &alpha_raw[token * self.n_v_heads..(token + 1) * self.n_v_heads];
                let recurrent = &mut gated[token * self.value_dim..(token + 1) * self.value_dim];
                self.token_step(
                    history, state, qkv_row, z_row, beta_row, alpha_row, recurrent,
                );
            }
        }
        let gated = dense(n_tokens, self.value_dim, gated)?;
        let mut output = Tensor::zeros_f32(Shape::new(vec![n_tokens, self.n_embd]))?;
        backend.mat_mul(&self.output, &gated, &mut output)?;
        let data = output
            .as_f32()
            .ok_or(ModelError::InvalidConfig("saída delta net deve ser F32"))?;
        Ok(data.to_vec())
    }

    // Projeta `qkv` e `z` do lote, devolvendo cada um em ordem de linha.
    fn project_qkvz(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        n_tokens: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        match &self.qkvz {
            QkvzWeights::Merged(weight) => {
                let stride = self.channels + self.value_dim;
                let all = project(backend, weight, input, n_tokens, stride)?;
                let mut qkv = Vec::with_capacity(n_tokens * self.channels);
                let mut z = Vec::with_capacity(n_tokens * self.value_dim);
                for token in 0..n_tokens {
                    let row = &all[token * stride..(token + 1) * stride];
                    qkv.extend_from_slice(&row[..self.channels]);
                    z.extend_from_slice(&row[self.channels..]);
                }
                Ok((qkv, z))
            }
            QkvzWeights::Separate { qkv, gate } => Ok((
                project(backend, qkv, input, n_tokens, self.channels)?,
                project(backend, gate, input, n_tokens, self.value_dim)?,
            )),
        }
    }

    // Projeta `beta` e `alpha` do lote, devolvendo cada um em ordem de linha.
    fn project_beta_alpha(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        n_tokens: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let heads = self.n_v_heads;
        match &self.beta_alpha {
            BetaAlphaWeights::Merged(weight) => {
                let all = project(backend, weight, input, n_tokens, 2 * heads)?;
                let mut beta = Vec::with_capacity(n_tokens * heads);
                let mut alpha = Vec::with_capacity(n_tokens * heads);
                for token in 0..n_tokens {
                    let row = &all[token * 2 * heads..(token + 1) * 2 * heads];
                    beta.extend_from_slice(&row[..heads]);
                    alpha.extend_from_slice(&row[heads..]);
                }
                Ok((beta, alpha))
            }
            BetaAlphaWeights::Separate { beta, alpha } => Ok((
                project(backend, beta, input, n_tokens, heads)?,
                project(backend, alpha, input, n_tokens, heads)?,
            )),
        }
    }
}
