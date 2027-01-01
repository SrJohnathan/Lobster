//! Passo causal de referência do Gemma 4 (caminho de um token).

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

use super::super::{Gemma4Cache, math, profile};
use super::{Gemma4Model, LinearWorkspace, TokenScratch};

/// Saídas opcionais de um passo do transformer, antes e depois da norma final.
pub(super) struct TokenOutputs<'a> {
    pub(super) logits: Option<&'a mut Tensor>,
    pub(super) hidden: Option<&'a mut Vec<f32>>,
}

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
        let mut x = embedding
            .into_f32()
            .ok_or(ModelError::InvalidConfig("embedding deve ser F32"))?;
        let emb_scale = (s.n_embd as f32).sqrt();
        for v in &mut x {
            *v *= emb_scale;
        }
        self.forward_input(backend, token, &x, cache, logits)
    }

    // Processa uma ativação de entrada já na escala esperada pelo transformer.
    pub(super) fn forward_input(
        &self,
        backend: &dyn Backend,
        token: usize,
        input: &[f32],
        cache: &mut Gemma4Cache,
        logits: Option<&mut Tensor>,
    ) -> Result<(), ModelError> {
        let mut scratch = cache.take_scratch();
        let result = self.forward_input_with(
            backend,
            token,
            input,
            cache,
            TokenOutputs {
                logits,
                hidden: None,
            },
            &mut scratch,
        );
        cache.put_scratch(scratch);
        result
    }

    // Corpo do passo de um token, reaproveitando os buffers do workspace.
    pub(super) fn forward_input_with(
        &self,
        backend: &dyn Backend,
        token: usize,
        input: &[f32],
        cache: &mut Gemma4Cache,
        outputs: TokenOutputs<'_>,
        scratch: &mut TokenScratch,
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let s = &c.summary;
        let position = cache.len();
        let embd = s.n_embd;
        scratch.x.clear();
        scratch.x.extend_from_slice(input);
        math::rope_sin_cos_into(
            position,
            &self.rope_local,
            &mut scratch.sin_local,
            &mut scratch.cos_local,
        );
        math::rope_sin_cos_into(
            position,
            &self.rope_global,
            &mut scratch.sin_global,
            &mut scratch.cos_global,
        );
        self.per_layer_inputs(
            backend,
            token,
            &scratch.x,
            &mut scratch.linear,
            &mut scratch.ple,
        )?;

        for (i, (layer, spec)) in self.layers.iter().zip(&c.layers).enumerate() {
            let dim = spec.head_dim;
            scratch.norm.clear();
            scratch.norm.extend_from_slice(&scratch.x);
            math::rms(&mut scratch.norm, Some(&layer.norm), s.rms_epsilon);
            let (sin, cos) = if spec.local {
                (&scratch.sin_local[..], &scratch.cos_local[..])
            } else {
                (&scratch.sin_global[..], &scratch.cos_global[..])
            };
            if spec.kv_source == i {
                let k_weight = layer
                    .k
                    .as_ref()
                    .ok_or(ModelError::InvalidConfig("K ausente"))?;
                match &layer.v {
                    Some(v_weight) => {
                        math::linear3_into(
                            &mut scratch.linear,
                            backend,
                            &layer.q,
                            k_weight,
                            v_weight,
                            &scratch.norm,
                            &mut scratch.q,
                            &mut scratch.k,
                            &mut scratch.v,
                        )?;
                    }
                    None => {
                        math::linear2_into(
                            &mut scratch.linear,
                            backend,
                            &layer.q,
                            k_weight,
                            &scratch.norm,
                            &mut scratch.q,
                            &mut scratch.k,
                        )?;
                        scratch.v.clear();
                        scratch.v.extend_from_slice(&scratch.k);
                    }
                }
                for head in scratch.q.chunks_exact_mut(dim) {
                    math::rms(head, Some(&layer.q_norm), s.rms_epsilon);
                }
                math::rope(&mut scratch.q, dim, sin, cos);
                let k_norm = layer
                    .k_norm
                    .as_ref()
                    .ok_or(ModelError::InvalidConfig("K norm ausente"))?;
                for head in scratch.k.chunks_exact_mut(dim) {
                    math::rms(head, Some(k_norm), s.rms_epsilon);
                }
                for head in scratch.v.chunks_exact_mut(dim) {
                    math::rms(head, None, s.rms_epsilon);
                }
                math::rope(&mut scratch.k, dim, sin, cos);
                cache.write(i, position, &scratch.k, &scratch.v, s.n_kv_heads, dim)?;
            } else {
                math::linear_into(
                    &mut scratch.linear,
                    backend,
                    &layer.q,
                    &scratch.norm,
                    &mut scratch.q,
                )?;
                for head in scratch.q.chunks_exact_mut(dim) {
                    math::rms(head, Some(&layer.q_norm), s.rms_epsilon);
                }
                math::rope(&mut scratch.q, dim, sin, cos);
            }
            let window = spec.local.then_some(c.window);
            let query = Tensor::from_f32(
                Shape::new(vec![s.n_heads, dim]),
                std::mem::take(&mut scratch.q),
            )?;
            let mut attn_tensor = Tensor::zeros_f32(Shape::new(vec![s.n_heads, dim]))?;
            let layer_keys = cache.keys(spec.kv_source)?;
            let layer_values = cache.values(spec.kv_source)?;
            backend.attention_windowed(
                &query,
                &layer_keys,
                &layer_values,
                position + 1,
                window,
                1.0,
                &mut attn_tensor,
            )?;
            scratch.q = query.into_f32().unwrap_or_default();
            scratch.attn = attn_tensor
                .into_f32()
                .ok_or(ModelError::InvalidConfig("atenção deve produzir F32"))?;
            math::linear_into(
                &mut scratch.linear,
                backend,
                &layer.attention_out,
                &scratch.attn,
                &mut scratch.projected,
            )?;
            math::rms(
                &mut scratch.projected,
                Some(&layer.attention_post),
                s.rms_epsilon,
            );
            for (a, b) in scratch.x.iter_mut().zip(&scratch.projected) {
                *a += *b;
            }

            scratch.norm.clear();
            scratch.norm.extend_from_slice(&scratch.x);
            math::rms(&mut scratch.norm, Some(&layer.ffn_norm), s.rms_epsilon);
            math::linear2_into(
                &mut scratch.linear,
                backend,
                &layer.gate,
                &layer.up,
                &scratch.norm,
                &mut scratch.gate,
                &mut scratch.up,
            )?;
            scratch.activated.resize(scratch.gate.len(), 0.0);
            profile::gelu_ffn(|| {
                math::gelu_mul(&scratch.gate, &scratch.up, &mut scratch.activated);
            });
            math::linear_into(
                &mut scratch.linear,
                backend,
                &layer.down,
                &scratch.activated,
                &mut scratch.projected,
            )?;
            math::rms(&mut scratch.projected, Some(&layer.ffn_post), s.rms_epsilon);
            for (a, b) in scratch.x.iter_mut().zip(&scratch.projected) {
                *a += *b;
            }

            profile::ple_gate(|| {
                math::linear_into(
                    &mut scratch.linear,
                    backend,
                    &layer.input_gate,
                    &scratch.x,
                    &mut scratch.gate_ple,
                )
            })?;
            let start = i * c.per_layer;
            scratch.gated.resize(scratch.gate_ple.len(), 0.0);
            profile::gelu_ple(|| {
                math::gelu_mul(
                    &scratch.gate_ple,
                    &scratch.ple[start..start + c.per_layer],
                    &mut scratch.gated,
                );
            });
            profile::ple_out(|| {
                math::linear_into(
                    &mut scratch.linear,
                    backend,
                    &layer.projection,
                    &scratch.gated,
                    &mut scratch.projected,
                )
            })?;
            math::rms(
                &mut scratch.projected,
                Some(&layer.post_norm),
                s.rms_epsilon,
            );
            for (a, b) in scratch.x.iter_mut().zip(&scratch.projected) {
                *a = (*a + *b) * layer.scale;
            }
        }
        // O hidden consumido pelo assistant MTP é o estado pós-norma final,
        // como na referência (transformers/vLLM/llama.cpp).
        if outputs.hidden.is_some() || outputs.logits.is_some() {
            math::rms(&mut scratch.x, Some(&self.output_norm), s.rms_epsilon);
        }
        if let Some(hidden) = outputs.hidden {
            hidden.clear();
            hidden.extend_from_slice(&scratch.x);
        }
        if let Some(logits) = outputs.logits {
            let input = Tensor::from_f32(Shape::new(vec![embd]), std::mem::take(&mut scratch.x))?;
            backend.mat_vec(
                self.output.as_ref().unwrap_or(&self.embedding),
                &input,
                logits,
            )?;
            scratch.x = input.into_f32().unwrap_or_default();
            if c.softcap > 0.0 {
                let values = logits
                    .as_f32_mut()
                    .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
                math::softcap(values, c.softcap);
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
        workspace: &mut LinearWorkspace,
        out: &mut Vec<f32>,
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let mut table = self.per_token.row(backend, token)?;
        profile::ple_proj(|| math::linear_into(workspace, backend, &self.per_projection, x, out))?;
        let scale = (c.summary.n_embd as f32).sqrt().recip();
        let inv_sqrt_two = std::f32::consts::FRAC_1_SQRT_2;
        let table_scale = (c.per_layer as f32).sqrt() * inv_sqrt_two;
        profile::ple_mix(|| {
            for (chunk, row) in out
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
        });
        Ok(())
    }
}
