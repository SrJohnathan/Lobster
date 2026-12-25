//! Forward em lote (prefill) do Gemma 4 denso.
//!
//! Os produtos lineares usam `mat_mul` (GEMM) para o lote inteiro; normas por
//! cabeça, RoPE e ativações são aplicadas por token, e a atenção usa
//! `attention_batch_windowed` sobre o cache KV contíguo.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

use super::super::{Gemma4Cache, math, profile};
use super::Gemma4Model;

/// Tokens processados por lote no prefill do Gemma 4.
pub(super) const GEMMA4_PREFILL_CHUNK: usize = 64;

// Produto linear em lote: `input` tem forma `[batch, colunas]` e o resultado
// `[batch, linhas]` volta como `Vec<f32>`.
fn linear(backend: &dyn Backend, weight: &Tensor, input: &Tensor) -> Result<Vec<f32>, ModelError> {
    let dims = weight.shape().dims();
    if dims.len() != 2 {
        return Err(ModelError::InvalidConfig("peso linear Gemma 4 inválido"));
    }
    let batch = input.shape().dims()[0];
    let mut output = Tensor::zeros_f32(Shape::new(vec![batch, dims[0]]))?;
    backend.mat_mul(weight, input, &mut output)?;
    output
        .into_f32()
        .ok_or(ModelError::InvalidConfig("saída linear deve ser F32"))
}

// Tensor `[batch, width]` a partir de um buffer F32 já preenchido.
fn rows_tensor(data: Vec<f32>, batch: usize, width: usize) -> Result<Tensor, ModelError> {
    Ok(Tensor::from_f32(Shape::new(vec![batch, width]), data)?)
}

// Aplica RMSNorm por linha em `data` com `width` valores por linha.
fn rms_rows(data: &mut [f32], width: usize, weight: Option<&[f32]>, epsilon: f32) {
    for row in data.chunks_exact_mut(width) {
        math::rms(row, weight, epsilon);
    }
}

// Seno e cosseno do RoPE de uma posição do lote (local e global).
struct RopeTables {
    sin_local: Vec<f32>,
    cos_local: Vec<f32>,
    sin_global: Vec<f32>,
    cos_global: Vec<f32>,
}

// Devolve `(sin, cos)` do tipo de camada (local ou global) para a posição.
fn rope_for(tables: &RopeTables, local: bool) -> (&[f32], &[f32]) {
    if local {
        (&tables.sin_local, &tables.cos_local)
    } else {
        (&tables.sin_global, &tables.cos_global)
    }
}

impl Gemma4Model {
    // Executa um lote de até `GEMMA4_PREFILL_CHUNK` tokens a partir de `cache.len()`.
    pub(super) fn forward_batch(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut Gemma4Cache,
        logits: Option<&mut Tensor>,
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let s = &c.summary;
        let batch = tokens.len();
        let start_position = cache.len();
        let embd = s.n_embd;

        // Embeddings do lote, com a mesma escala aplicada no caminho unitário.
        let mut x_tensor = Tensor::zeros_f32(Shape::new(vec![batch, embd]))?;
        backend.embedding_batch(&self.embedding, tokens, &mut x_tensor)?;
        let mut x = x_tensor
            .into_f32()
            .ok_or(ModelError::InvalidConfig("embeddings devem ser F32"))?;
        let emb_scale = (embd as f32).sqrt();
        for value in &mut x {
            *value *= emb_scale;
        }

        // PLE: projeção do embedding em lote + linha da tabela por token.
        let ple_width = c.per_layer * s.n_layers;
        let x_tensor = rows_tensor(x.clone(), batch, embd)?;
        let mut ple = linear(backend, &self.per_projection, &x_tensor)?;
        drop(x_tensor);
        let scale = (embd as f32).sqrt().recip();
        let inv_sqrt_two = std::f32::consts::FRAC_1_SQRT_2;
        let table_scale = (c.per_layer as f32).sqrt() * inv_sqrt_two;
        for (token, projected) in ple.chunks_exact_mut(ple_width).enumerate() {
            let mut table = self.per_token.row(backend, tokens[token] as usize)?;
            for (chunk, row) in projected
                .chunks_exact_mut(c.per_layer)
                .zip(table.chunks_exact_mut(c.per_layer))
            {
                for value in chunk.iter_mut() {
                    *value *= scale;
                }
                math::rms(chunk, Some(&self.per_norm), s.rms_epsilon);
                for (p, t) in chunk.iter_mut().zip(row) {
                    *p = *p * inv_sqrt_two + *t * table_scale;
                }
            }
        }

        // Seno e cosseno do RoPE por posição do lote (reutilizados nas 35 camadas).
        let rope_cache: Vec<RopeTables> = (0..batch)
            .map(|t| {
                let position = start_position + t;
                let (sin_local, cos_local) = math::rope_sin_cos(position, &self.rope_local);
                let (sin_global, cos_global) = math::rope_sin_cos(position, &self.rope_global);
                RopeTables {
                    sin_local,
                    cos_local,
                    sin_global,
                    cos_global,
                }
            })
            .collect();

        for (i, (layer, spec)) in self.layers.iter().zip(&c.layers).enumerate() {
            let dim = spec.head_dim;
            let q_dim = s.n_heads * dim;
            let kv_dim = s.n_kv_heads * dim;
            let ffn = spec.ffn;

            // Atenção: normas, projeções em lote, RoPE/norma por cabeça.
            let mut norm = x.clone();
            rms_rows(&mut norm, embd, Some(&layer.norm), s.rms_epsilon);
            let norm_tensor = rows_tensor(norm, batch, embd)?;
            let mut q = linear(backend, &layer.q, &norm_tensor)?;
            for t in 0..batch {
                let row = &mut q[t * q_dim..(t + 1) * q_dim];
                for head in row.chunks_exact_mut(dim) {
                    math::rms(head, Some(&layer.q_norm), s.rms_epsilon);
                }
                let (sin, cos) = rope_for(&rope_cache[t], spec.local);
                math::rope(row, dim, sin, cos);
            }
            if spec.kv_source == i {
                let k_weight = layer
                    .k
                    .as_ref()
                    .ok_or(ModelError::InvalidConfig("K ausente"))?;
                let mut k = linear(backend, k_weight, &norm_tensor)?;
                let mut v = match &layer.v {
                    Some(weight) => linear(backend, weight, &norm_tensor)?,
                    None => k.clone(),
                };
                let k_norm = layer
                    .k_norm
                    .as_ref()
                    .ok_or(ModelError::InvalidConfig("K norm ausente"))?;
                for t in 0..batch {
                    let k_row = &mut k[t * kv_dim..(t + 1) * kv_dim];
                    let v_row = &mut v[t * kv_dim..(t + 1) * kv_dim];
                    for head in k_row.chunks_exact_mut(dim) {
                        math::rms(head, Some(k_norm), s.rms_epsilon);
                    }
                    for head in v_row.chunks_exact_mut(dim) {
                        math::rms(head, None, s.rms_epsilon);
                    }
                    let (sin, cos) = rope_for(&rope_cache[t], spec.local);
                    math::rope(k_row, dim, sin, cos);
                    cache.write(i, start_position + t, k_row, v_row, s.n_kv_heads, dim)?;
                }
            }
            drop(norm_tensor);
            let mut q3 = rows_tensor(q, batch, q_dim)?;
            q3.reshape(Shape::new(vec![batch, s.n_heads, dim]))?;
            let mut attn = Tensor::zeros_f32(Shape::new(vec![batch, s.n_heads, dim]))?;
            let window = spec.local.then_some(c.window);
            backend.attention_batch_windowed(
                &q3,
                cache.keys(spec.kv_source)?,
                cache.values(spec.kv_source)?,
                start_position,
                window,
                1.0,
                &mut attn,
            )?;
            attn.reshape(Shape::new(vec![batch, q_dim]))?;
            let mut projected = linear(backend, &layer.attention_out, &attn)?;
            rms_rows(
                &mut projected,
                embd,
                Some(&layer.attention_post),
                s.rms_epsilon,
            );
            for (a, b) in x.iter_mut().zip(&projected) {
                *a += *b;
            }

            // FFN: gate/up em lote, GELU por token, down em lote.
            let mut norm = x.clone();
            rms_rows(&mut norm, embd, Some(&layer.ffn_norm), s.rms_epsilon);
            let norm_tensor = rows_tensor(norm, batch, embd)?;
            let gate = linear(backend, &layer.gate, &norm_tensor)?;
            let up = linear(backend, &layer.up, &norm_tensor)?;
            let mut activated = vec![0.0f32; batch * ffn];
            for t in 0..batch {
                let range = t * ffn..(t + 1) * ffn;
                profile::gelu(|| {
                    math::gelu_mul(
                        &gate[range.clone()],
                        &up[range.clone()],
                        &mut activated[range],
                    )
                });
            }
            let activated_tensor = rows_tensor(activated, batch, ffn)?;
            let mut down = linear(backend, &layer.down, &activated_tensor)?;
            rms_rows(&mut down, embd, Some(&layer.ffn_post), s.rms_epsilon);
            for (a, b) in x.iter_mut().zip(&down) {
                *a += *b;
            }

            // PLE por camada: gate sobre `x`, GELU com o PLE e projeção de volta.
            let x_tensor = rows_tensor(x.clone(), batch, embd)?;
            let gate_ple = linear(backend, &layer.input_gate, &x_tensor)?;
            drop(x_tensor);
            let per_layer = c.per_layer;
            let mut gated = vec![0.0f32; batch * per_layer];
            for t in 0..batch {
                let start = t * ple_width + i * per_layer;
                let out_range = t * per_layer..(t + 1) * per_layer;
                let ple_row = &ple[start..start + per_layer];
                let gate_row = &gate_ple[out_range.clone()];
                profile::gelu(|| math::gelu_mul(gate_row, ple_row, &mut gated[out_range]));
            }
            let gated_tensor = rows_tensor(gated, batch, per_layer)?;
            let mut projected = linear(backend, &layer.projection, &gated_tensor)?;
            rms_rows(&mut projected, embd, Some(&layer.post_norm), s.rms_epsilon);
            for (a, b) in x.iter_mut().zip(&projected) {
                *a = (*a + *b) * layer.scale;
            }
        }
        cache.commit_batch(batch);

        if let Some(logits) = logits {
            let mut last = x[(batch - 1) * embd..batch * embd].to_vec();
            math::rms(&mut last, Some(&self.output_norm), s.rms_epsilon);
            let input = Tensor::from_f32(Shape::new(vec![embd]), last)?;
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
        Ok(())
    }
}
