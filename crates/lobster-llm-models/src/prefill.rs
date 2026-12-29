//! Forward em lote (prefill) de vários tokens com atenção causal.

use lobster_core_backend::{Backend, RopeParams};
use lobster_core_tensor::{Shape, Tensor};

use crate::batch_workspace::BatchWorkspace;
use crate::error::ModelError;
use crate::kv_cache::KvCache;
use crate::llama::LlamaModel;

/// Quantidade máxima de tokens processados por lote no prefill.
pub(crate) const PREFILL_CHUNK: usize = 64;

impl LlamaModel {
    /// Processa um lote de até `PREFILL_CHUNK` tokens a partir da posição atual.
    ///
    /// Escreve os logits do último token do lote em `logits`.
    pub(crate) fn forward_batch(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut KvCache,
        output_weight: &Tensor,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        let batch = tokens.len();
        let mut ws = BatchWorkspace::new(&self.config, batch)?;

        backend.embedding_batch(&self.weights.token_embd, tokens, &mut ws.x)?;
        self.forward_batch_workspace(backend, ws, cache, output_weight, logits)
    }

    /// Executa um lote já embutido, compartilhando a atenção causal com o texto.
    pub(crate) fn forward_batch_workspace(
        &self,
        backend: &dyn Backend,
        mut ws: BatchWorkspace,
        cache: &mut KvCache,
        output_weight: &Tensor,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        let config = &self.config;
        let batch = ws.x.shape().dims()[0];
        let start_position = cache.len();
        let head_dim = config.head_dim;
        let q_dim = config.n_heads * head_dim;
        let kv_dim = config.n_kv_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        for (index, layer) in self.weights.layers.iter().enumerate() {
            backend.rms_norm_batch(&ws.x, &layer.attn_norm, config.rms_epsilon, &mut ws.norm)?;
            backend.mat_mul(&layer.attn_q, &ws.norm, &mut ws.q)?;
            backend.mat_mul(&layer.attn_k, &ws.norm, &mut ws.k)?;
            backend.mat_mul(&layer.attn_v, &ws.norm, &mut ws.v)?;
            if let Some(bias) = &layer.attn_q_bias {
                backend.add_bias_in_place(&mut ws.q, bias)?;
            }
            if let Some(bias) = &layer.attn_k_bias {
                backend.add_bias_in_place(&mut ws.k, bias)?;
            }
            if let Some(bias) = &layer.attn_v_bias {
                backend.add_bias_in_place(&mut ws.v, bias)?;
            }

            ws.q.reshape(Shape::new(vec![batch, config.n_heads, head_dim]))?;
            ws.k.reshape(Shape::new(vec![batch, config.n_kv_heads, head_dim]))?;
            ws.v.reshape(Shape::new(vec![batch, config.n_kv_heads, head_dim]))?;

            backend.rope_batch(
                &mut ws.q,
                RopeParams {
                    position: start_position,
                    n_heads: config.n_heads,
                    head_dim,
                    rope_dim: config.rope_dim,
                    freq_base: config.rope_theta,
                    rope_type: config.rope_type(),
                },
            )?;
            backend.rope_batch(
                &mut ws.k,
                RopeParams {
                    position: start_position,
                    n_heads: config.n_kv_heads,
                    head_dim,
                    rope_dim: config.rope_dim,
                    freq_base: config.rope_theta,
                    rope_type: config.rope_type(),
                },
            )?;

            cache.write_batch(index, start_position, &ws.k, &ws.v, batch)?;

            ws.attn_out
                .reshape(Shape::new(vec![batch, config.n_heads, head_dim]))?;
            let layer_keys = cache.keys(index);
            let layer_values = cache.values(index);
            backend.attention_batch(
                &ws.q,
                &layer_keys,
                &layer_values,
                start_position,
                scale,
                &mut ws.attn_out,
            )?;

            // Volta às visões 2D usadas por mat_mul.
            ws.q.reshape(Shape::new(vec![batch, q_dim]))?;
            ws.k.reshape(Shape::new(vec![batch, kv_dim]))?;
            ws.v.reshape(Shape::new(vec![batch, kv_dim]))?;
            ws.attn_out.reshape(Shape::new(vec![batch, q_dim]))?;

            backend.mat_mul(&layer.attn_output, &ws.attn_out, &mut ws.projected)?;
            backend.add(&ws.x, &ws.projected, &mut ws.norm)?;
            std::mem::swap(&mut ws.x, &mut ws.norm);

            backend.rms_norm_batch(&ws.x, &layer.ffn_norm, config.rms_epsilon, &mut ws.norm)?;
            backend.mat_mul(&layer.ffn_gate, &ws.norm, &mut ws.gate)?;
            backend.mat_mul(&layer.ffn_up, &ws.norm, &mut ws.up)?;
            backend.swiglu(&ws.gate, &ws.up, &mut ws.ffn)?;
            backend.mat_mul(&layer.ffn_down, &ws.ffn, &mut ws.projected)?;
            backend.add(&ws.x, &ws.projected, &mut ws.norm)?;
            std::mem::swap(&mut ws.x, &mut ws.norm);
        }

        // Apenas o último token do lote precisa dos logits.
        let x_values =
            ws.x.as_f32()
                .ok_or(ModelError::InvalidConfig("workspace em lote deve ser F32"))?;
        let last_start = (batch - 1) * config.n_embd;
        let last_row = Tensor::from_f32(
            Shape::new(vec![config.n_embd]),
            x_values[last_start..last_start + config.n_embd].to_vec(),
        )?;
        let mut norm = Tensor::zeros_f32(Shape::new(vec![config.n_embd]))?;
        backend.rms_norm(
            &last_row,
            &self.weights.output_norm,
            config.rms_epsilon,
            &mut norm,
        )?;
        backend.mat_vec(output_weight, &norm, logits)?;
        cache.advance_by(batch)?;
        Ok(())
    }
}
