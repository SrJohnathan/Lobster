//! Passo causal de referência do Gemma 4.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

use super::super::{Gemma4Cache, cache::Entry, math, profile};
use super::Gemma4Model;

impl Gemma4Model {
    // Calcula um token e só avança o cache após concluir todas as camadas.
    pub(super) fn forward_token(
        &self,
        backend: &dyn Backend,
        token: usize,
        cache: &mut Gemma4Cache,
        logits: Option<&mut Tensor>,
    ) -> Result<(), ModelError> {
        let s = &self.config.summary;
        let mut embedding = Tensor::zeros_f32(Shape::new(vec![s.n_embd]))?;
        backend.embedding(&self.embedding, token, &mut embedding)?;
        let mut x = embedding.to_f32();
        let emb_scale = (s.n_embd as f32).sqrt();
        for v in &mut x {
            *v *= emb_scale;
        }
        self.forward_input(backend, token, x, cache, logits)
    }

    // Processa uma ativação de entrada já na escala esperada pelo transformer.
    pub(super) fn forward_input(
        &self,
        backend: &dyn Backend,
        token: usize,
        mut x: Vec<f32>,
        cache: &mut Gemma4Cache,
        logits: Option<&mut Tensor>,
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let s = &c.summary;
        let position = cache.len();
        let ple = self.per_layer_inputs(backend, token, &x)?;

        for (i, (layer, spec)) in self.layers.iter().zip(&c.layers).enumerate() {
            let dim = spec.head_dim;
            let mut norm = x.clone();
            math::rms(&mut norm, Some(&layer.norm.to_f32()), s.rms_epsilon);
            let mut q = math::linear(backend, &layer.q, &norm)?;
            for head in q.chunks_exact_mut(dim) {
                math::rms(head, Some(&layer.q_norm), s.rms_epsilon);
            }
            let theta = if spec.local {
                c.local_theta
            } else {
                s.rope_theta
            };
            let factors = if spec.local {
                None
            } else {
                Some(self.rope_factors.as_slice())
            };
            math::rope(&mut q, dim, position, theta, factors);
            if spec.kv_source == i {
                let k_weight = layer
                    .k
                    .as_ref()
                    .ok_or(ModelError::InvalidConfig("K ausente"))?;
                let mut k = math::linear(backend, k_weight, &norm)?;
                let mut v = match &layer.v {
                    Some(weight) => math::linear(backend, weight, &norm)?,
                    None => k.clone(),
                };
                let k_norm = layer
                    .k_norm
                    .as_ref()
                    .ok_or(ModelError::InvalidConfig("K norm ausente"))?;
                for head in k.chunks_exact_mut(dim) {
                    math::rms(head, Some(k_norm), s.rms_epsilon);
                }
                for head in v.chunks_exact_mut(dim) {
                    math::rms(head, None, s.rms_epsilon);
                }
                math::rope(&mut k, dim, position, theta, factors);
                cache.layers[i].push(Entry { keys: k, values: v });
            }
            let window = if spec.local { Some(c.window) } else { None };
            let attn = math::attention(
                &q,
                &cache.layers[spec.kv_source],
                s.n_heads,
                s.n_kv_heads,
                dim,
                window,
            );
            let mut projected = math::linear(backend, &layer.attention_out, &attn)?;
            math::rms(&mut projected, Some(&layer.attention_post), s.rms_epsilon);
            for (a, b) in x.iter_mut().zip(projected) {
                *a += b;
            }

            let mut norm = x.clone();
            math::rms(&mut norm, Some(&layer.ffn_norm), s.rms_epsilon);
            let gate = math::linear(backend, &layer.gate, &norm)?;
            let up = math::linear(backend, &layer.up, &norm)?;
            let activated: Vec<f32> = profile::gelu(|| {
                gate.iter()
                    .zip(up)
                    .map(|(g, u)| math::gelu(*g) * u)
                    .collect()
            });
            let mut down = math::linear(backend, &layer.down, &activated)?;
            math::rms(&mut down, Some(&layer.ffn_post), s.rms_epsilon);
            for (a, b) in x.iter_mut().zip(down) {
                *a += b;
            }

            let gate = math::linear(backend, &layer.input_gate, &x)?;
            let start = i * c.per_layer;
            let gated: Vec<f32> = profile::gelu(|| {
                gate.iter()
                    .zip(&ple[start..start + c.per_layer])
                    .map(|(g, p)| math::gelu(*g) * p)
                    .collect()
            });
            let mut projected = math::linear(backend, &layer.projection, &gated)?;
            math::rms(&mut projected, Some(&layer.post_norm), s.rms_epsilon);
            for (a, b) in x.iter_mut().zip(projected) {
                *a = (*a + b) * layer.scale;
            }
        }
        if let Some(logits) = logits {
            math::rms(&mut x, Some(&self.output_norm), s.rms_epsilon);
            let input = Tensor::from_f32(Shape::new(vec![s.n_embd]), x)?;
            backend.mat_vec(
                self.output.as_ref().unwrap_or(&self.embedding),
                &input,
                logits,
            )?;
            if c.softcap > 0.0 {
                let values = logits
                    .as_f32_mut()
                    .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
                for v in values {
                    *v = c.softcap * (*v / c.softcap).tanh();
                }
            }
        }
        cache.commit();
        Ok(())
    }

    // Combina a linha de embedding PLE com a projeção do embedding de entrada.
    fn per_layer_inputs(
        &self,
        backend: &dyn Backend,
        token: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.config;
        let mut table = self.per_token.row(backend, token)?;
        let mut projected = math::linear(backend, &self.per_projection, x)?;
        let scale = (c.summary.n_embd as f32).sqrt().recip();
        let inv_sqrt_two = std::f32::consts::FRAC_1_SQRT_2;
        let table_scale = (c.per_layer as f32).sqrt() * inv_sqrt_two;
        for (chunk, row) in projected
            .chunks_exact_mut(c.per_layer)
            .zip(table.chunks_exact_mut(c.per_layer))
        {
            for v in chunk.iter_mut() {
                *v *= scale;
            }
            math::rms(chunk, Some(&self.per_norm), c.summary.rms_epsilon);
            for (p, t) in chunk.iter_mut().zip(row) {
                *p = *p * inv_sqrt_two + *t * table_scale;
            }
        }
        Ok(projected)
    }
}
