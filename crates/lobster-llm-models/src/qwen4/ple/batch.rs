//! Caminho em lote da camada PLE (prefill).
//!
//! Os hashes e o `embedding_batch` rodam para todos os tokens em ordem, as
//! projeções `key` e `value` viram um `mat_mul` sobre o lote inteiro e as
//! normas agrupadas, o gate e a conv causal continuam por token, porque a conv
//! depende do histórico anterior.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::super::math;
use super::super::ple_cache::PleCache;
use super::{PleLayer, hash, steps};

impl PleLayer {
    /// Processa `tokens.len()` tokens em lote, com projeções `mat_mul`.
    ///
    /// `hidden` tem `n_tokens * hc * n_embd` valores F32 em ordem; o resultado
    /// tem a mesma forma e equivale a repetir [`Self::forward_token`]. Erros:
    /// erro do backend ou de alocação.
    pub(super) fn forward_batch_impl(
        &self,
        backend: &dyn Backend,
        hidden: &[f32],
        tokens: &[u32],
        layer_cache: &mut PleCache,
    ) -> Result<Vec<f32>, ModelError> {
        let n_tokens = tokens.len();
        let stride = self.hc * self.n_embd;
        // Cada token escolhe uma linha por cabeça; o histórico de tokens
        // (`prev`) avança na ordem do lote, igual ao caminho por token.
        let mut rows = Vec::with_capacity(n_tokens * self.n_heads);
        {
            let (_history, prev) = layer_cache.parts_mut();
            let mut token_rows = vec![0u32; self.n_heads];
            for &token in tokens {
                hash::ngram_rows(token, prev.as_slice(), &self.config, &mut token_rows)?;
                rows.extend_from_slice(&token_rows);
                hash::push_token(prev, token, self.ngram_size - 1);
            }
        }
        let mut gathered = Tensor::zeros_f32(Shape::new(vec![rows.len(), self.head_dim]))?;
        backend.embedding_batch(&self.table, &rows, &mut gathered)?;
        let embedding_values = gathered
            .as_f32()
            .ok_or(ModelError::InvalidConfig("embedding PLE deve ser F32"))?
            .to_vec();
        let embedding = Tensor::from_f32(
            Shape::new(vec![n_tokens, self.n_heads * self.head_dim]),
            embedding_values,
        )?;
        let key = self.project(backend, &self.key, &embedding, n_tokens, stride)?;
        let value = self.project(backend, &self.value, &embedding, n_tokens, self.n_embd)?;
        let mut outputs = Vec::with_capacity(hidden.len());
        let (history, _prev) = layer_cache.parts_mut();
        for token in 0..n_tokens {
            let input = &hidden[token * stride..(token + 1) * stride];
            let key_row = &key[token * stride..(token + 1) * stride];
            let value_row = &value[token * self.n_embd..(token + 1) * self.n_embd];
            let output = self.token_combine(history, input, key_row, value_row)?;
            outputs.extend_from_slice(&output);
        }
        Ok(outputs)
    }

    // Aplica norma da chave/consulta, gate, norma da conv e conv causal.
    fn token_combine(
        &self,
        history: &mut [f32],
        hidden: &[f32],
        key: &[f32],
        value: &[f32],
    ) -> Result<Vec<f32>, ModelError> {
        let stride = self.hc * self.n_embd;
        let mut key_norm = vec![0.0f32; stride];
        let mut query_norm = vec![0.0f32; stride];
        math::grouped_rms_norm(
            key,
            &self.norm_key,
            self.n_embd,
            self.epsilon,
            &mut key_norm,
        );
        math::grouped_rms_norm(
            hidden,
            &self.norm_query,
            self.n_embd,
            self.epsilon,
            &mut query_norm,
        );
        let mut gates = vec![0.0f32; self.hc];
        steps::gate_streams(&key_norm, &query_norm, self.n_embd, &mut gates);
        let mut gated = vec![0.0f32; stride];
        for (stream, &gate) in gates.iter().enumerate() {
            let base = stream * self.n_embd;
            for (slot, &source) in gated[base..base + self.n_embd].iter_mut().zip(value) {
                *slot = source * gate;
            }
        }
        let mut normalized = vec![0.0f32; stride];
        math::grouped_rms_norm(
            &gated,
            &self.norm_conv,
            self.n_embd,
            self.epsilon,
            &mut normalized,
        );
        let mut conv = vec![0.0f32; stride];
        steps::conv_step(
            history,
            stride,
            self.conv_kernel,
            self.ngram_size,
            &self.conv1d,
            &normalized,
            &mut conv,
        );
        Ok(hidden
            .iter()
            .zip(&gated)
            .zip(&conv)
            .map(|((&h, &g), &c)| h + g + c)
            .collect())
    }

    // Projeção `[rows, n_embd]` sobre o lote `[n_tokens, n_embd]`.
    fn project(
        &self,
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
            .ok_or(ModelError::InvalidConfig("projeção PLE deve ser F32"))?;
        Ok(data.to_vec())
    }
}
