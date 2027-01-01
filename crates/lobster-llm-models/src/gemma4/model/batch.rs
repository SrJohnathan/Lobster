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
use super::batch_scratch::ScratchTensor;

/// Tokens processados por lote no prefill do Gemma 4.
pub(super) const GEMMA4_PREFILL_CHUNK: usize = 128;

/// Tamanho efetivo do bloco de prefill.
///
/// `LOBSTER_PREFILL_CHUNK=<n>` substitui `GEMMA4_PREFILL_CHUNK` para A/B de
/// tamanho de bloco; zero ou valor inválido usa o padrão.
pub(super) fn prefill_chunk() -> usize {
    static CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        std::env::var("LOBSTER_PREFILL_CHUNK")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(GEMMA4_PREFILL_CHUNK)
    })
}

// Aplica RMSNorm por linha em `data` com `width` valores por linha.
fn rms_rows(data: &mut [f32], width: usize, weight: Option<&[f32]>, epsilon: f32) {
    for row in data.chunks_exact_mut(width) {
        math::rms(row, weight, epsilon);
    }
}

// Copia `src` para o rascunho de norma e aplica RMSNorm por linha.
fn rms_copy_into(
    scratch: &mut ScratchTensor,
    src: &[f32],
    batch: usize,
    width: usize,
    weight: Option<&[f32]>,
    epsilon: f32,
) -> Result<(), ModelError> {
    let dst = scratch.get_f32_mut(batch, width)?;
    dst.copy_from_slice(src);
    rms_rows(dst, width, weight, epsilon);
    Ok(())
}

// Produto linear em lote gravando no rascunho de saída.
fn linear_into(
    backend: &dyn Backend,
    weight: &Tensor,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<(), ModelError> {
    backend.mat_mul(weight, input, output)?;
    Ok(())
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

/// Rascunhos reutilizados por todas as camadas de um lote de prefill.
struct BatchScratch {
    norm: ScratchTensor,
    q: ScratchTensor,
    k: ScratchTensor,
    v: ScratchTensor,
    attn: ScratchTensor,
    projected: ScratchTensor,
    gate: ScratchTensor,
    up: ScratchTensor,
    activated: ScratchTensor,
    ple: ScratchTensor,
    gate_ple: ScratchTensor,
    gated: ScratchTensor,
}

impl BatchScratch {
    const fn new() -> Self {
        Self {
            norm: ScratchTensor::new(),
            q: ScratchTensor::new(),
            k: ScratchTensor::new(),
            v: ScratchTensor::new(),
            attn: ScratchTensor::new(),
            projected: ScratchTensor::new(),
            gate: ScratchTensor::new(),
            up: ScratchTensor::new(),
            activated: ScratchTensor::new(),
            ple: ScratchTensor::new(),
            gate_ple: ScratchTensor::new(),
            gated: ScratchTensor::new(),
        }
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
        self.forward_batch_inner(backend, tokens, cache, logits, None)
    }

    // Verifica todos os tokens e conserva cada linha de hidden e logits.
    pub(super) fn forward_batch_with_outputs(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut Gemma4Cache,
        logits: &mut Vec<f32>,
        hidden: &mut Vec<f32>,
    ) -> Result<(), ModelError> {
        self.forward_batch_inner(backend, tokens, cache, None, Some((logits, hidden)))
    }

    // Núcleo comum; `outputs` impede reduzir o lote antes das camadas compartilhadas.
    fn forward_batch_inner(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut Gemma4Cache,
        logits: Option<&mut Tensor>,
        outputs: Option<(&mut Vec<f32>, &mut Vec<f32>)>,
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let s = &c.summary;
        let batch = tokens.len();
        let start_position = cache.len();
        // Número de tokens ainda ativos e posição/índice do primeiro deles.
        // Camadas com KV compartilhado não escrevem no cache, então o sufixo
        // compartilhado só precisa do último token quando há logits.
        let mut active = batch;
        let mut active_start = start_position;
        let mut token_offset = 0usize;
        let embd = s.n_embd;
        let mut scratch = BatchScratch::new();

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
        scratch.norm.get_f32_mut(batch, embd)?.copy_from_slice(&x);
        let ple_input = scratch.norm.get(batch, embd)?;
        let ple_output = scratch.ple.get(batch, ple_width)?;
        profile::ple_proj(|| linear_into(backend, &self.per_projection, ple_input, ple_output))?;
        let scale = (embd as f32).sqrt().recip();
        let inv_sqrt_two = std::f32::consts::FRAC_1_SQRT_2;
        let table_scale = (c.per_layer as f32).sqrt() * inv_sqrt_two;
        let ple = scratch.ple.get_f32_mut(batch, ple_width)?;
        for (token, projected) in ple.chunks_exact_mut(ple_width).enumerate() {
            let mut table = self.per_token.row(backend, tokens[token] as usize)?;
            profile::ple_mix(|| {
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
            });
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
            let own_kv = spec.kv_source == i;

            // A partir da primeira camada com KV compartilhado não há mais
            // escritas no cache. Em lotes intermediários (sem logits) o sufixo
            // é dispensável; no lote final só o último token pode influenciar
            // os logits, então reduzo o estado ativo a ele.
            if !own_kv {
                if logits.is_none() && outputs.is_none() {
                    break;
                }
                if active > 1 && outputs.is_none() {
                    let last = (batch - 1) * embd;
                    x = x[last..last + embd].to_vec();
                    active = 1;
                    active_start = start_position + batch - 1;
                    token_offset = batch - 1;
                }
            }

            // Atenção: normas, projeções em lote, RoPE/norma por cabeça.
            rms_copy_into(
                &mut scratch.norm,
                &x,
                active,
                embd,
                Some(&layer.norm),
                s.rms_epsilon,
            )?;
            let norm_t = scratch.norm.get(active, embd)?;
            let q_t = scratch.q.get(active, q_dim)?;
            linear_into(backend, &layer.q, norm_t, q_t)?;
            let q = scratch.q.get_f32_mut(active, q_dim)?;
            for t in 0..active {
                let row = &mut q[t * q_dim..(t + 1) * q_dim];
                for head in row.chunks_exact_mut(dim) {
                    math::rms(head, Some(&layer.q_norm), s.rms_epsilon);
                }
                let (sin, cos) = rope_for(&rope_cache[token_offset + t], spec.local);
                math::rope(row, dim, sin, cos);
            }
            if own_kv {
                let k_weight = layer
                    .k
                    .as_ref()
                    .ok_or(ModelError::InvalidConfig("K ausente"))?;
                let norm_t = scratch.norm.get(active, embd)?;
                let k_t = scratch.k.get(active, kv_dim)?;
                linear_into(backend, k_weight, norm_t, k_t)?;
                match &layer.v {
                    Some(weight) => {
                        let v_t = scratch.v.get(active, kv_dim)?;
                        linear_into(backend, weight, norm_t, v_t)?;
                    }
                    None => {
                        let k_values = scratch.k.get_f32(active, kv_dim)?;
                        let v_values = scratch.v.get_f32_mut(active, kv_dim)?;
                        v_values.copy_from_slice(k_values);
                    }
                }
                let k_norm = layer
                    .k_norm
                    .as_ref()
                    .ok_or(ModelError::InvalidConfig("K norm ausente"))?;
                let k = scratch.k.get_f32_mut(active, kv_dim)?;
                let v = scratch.v.get_f32_mut(active, kv_dim)?;
                for t in 0..active {
                    let k_row = &mut k[t * kv_dim..(t + 1) * kv_dim];
                    let v_row = &mut v[t * kv_dim..(t + 1) * kv_dim];
                    for head in k_row.chunks_exact_mut(dim) {
                        math::rms(head, Some(k_norm), s.rms_epsilon);
                    }
                    for head in v_row.chunks_exact_mut(dim) {
                        math::rms(head, None, s.rms_epsilon);
                    }
                    let (sin, cos) = rope_for(&rope_cache[token_offset + t], spec.local);
                    math::rope(k_row, dim, sin, cos);
                    cache.write(i, active_start + t, k_row, v_row, s.n_kv_heads, dim)?;
                }
            }
            let q_t = scratch.q.get(active, q_dim)?;
            q_t.reshape(Shape::new(vec![active, s.n_heads, dim]))?;
            let attn_t = scratch.attn.get(active, q_dim)?;
            attn_t.reshape(Shape::new(vec![active, s.n_heads, dim]))?;
            let window = spec.local.then_some(c.window);
            let layer_keys = cache.keys(spec.kv_source)?;
            let layer_values = cache.values(spec.kv_source)?;
            backend.attention_batch_windowed(
                q_t,
                &layer_keys,
                &layer_values,
                active_start,
                window,
                1.0,
                attn_t,
            )?;
            q_t.reshape(Shape::new(vec![active, q_dim]))?;
            attn_t.reshape(Shape::new(vec![active, q_dim]))?;
            let attn_t = scratch.attn.get(active, q_dim)?;
            let projected_t = scratch.projected.get(active, embd)?;
            linear_into(backend, &layer.attention_out, attn_t, projected_t)?;
            let projected = scratch.projected.get_f32_mut(active, embd)?;
            rms_rows(projected, embd, Some(&layer.attention_post), s.rms_epsilon);
            for (a, b) in x.iter_mut().zip(&*projected) {
                *a += *b;
            }

            // FFN: gate/up em lote, GELU por token, down em lote.
            rms_copy_into(
                &mut scratch.norm,
                &x,
                active,
                embd,
                Some(&layer.ffn_norm),
                s.rms_epsilon,
            )?;
            let norm_t = scratch.norm.get(active, embd)?;
            let gate_t = scratch.gate.get(active, ffn)?;
            linear_into(backend, &layer.gate, norm_t, gate_t)?;
            let norm_t = scratch.norm.get(active, embd)?;
            let up_t = scratch.up.get(active, ffn)?;
            linear_into(backend, &layer.up, norm_t, up_t)?;
            let gate = scratch.gate.get_f32(active, ffn)?;
            let up = scratch.up.get_f32(active, ffn)?;
            let activated = scratch.activated.get_f32_mut(active, ffn)?;
            // Com `ffn` múltiplo de 32 cada token percorre os mesmos blocos
            // vetoriais em lote ou isolado, mantendo paridade bit a bit; para
            // larguras menores o caminho escalar depende do alinhamento por
            // token, então aplicamos o GELU token a token.
            profile::gelu_ffn(|| {
                if ffn % 32 == 0 {
                    math::gelu_mul(gate, up, activated);
                } else {
                    for t in 0..active {
                        let range = t * ffn..(t + 1) * ffn;
                        math::gelu_mul(
                            &gate[range.clone()],
                            &up[range.clone()],
                            &mut activated[range],
                        );
                    }
                }
            });
            let activated_t = scratch.activated.get(active, ffn)?;
            let down_t = scratch.projected.get(active, embd)?;
            linear_into(backend, &layer.down, activated_t, down_t)?;
            let down = scratch.projected.get_f32_mut(active, embd)?;
            rms_rows(down, embd, Some(&layer.ffn_post), s.rms_epsilon);
            for (a, b) in x.iter_mut().zip(&*down) {
                *a += *b;
            }

            // PLE por camada: gate sobre `x`, GELU com o PLE e projeção de volta.
            scratch.norm.get_f32_mut(active, embd)?.copy_from_slice(&x);
            let norm_t = scratch.norm.get(active, embd)?;
            let gate_ple_t = scratch.gate_ple.get(active, c.per_layer)?;
            profile::ple_gate(|| linear_into(backend, &layer.input_gate, norm_t, gate_ple_t))?;
            let per_layer = c.per_layer;
            let gate_ple = scratch.gate_ple.get_f32(active, per_layer)?;
            let gated = scratch.gated.get_f32_mut(active, per_layer)?;
            let ple = scratch.ple.get_f32(batch, ple_width)?;
            for t in 0..active {
                let source = token_offset + t;
                let start = source * ple_width + i * per_layer;
                let out_range = t * per_layer..(t + 1) * per_layer;
                let ple_row = &ple[start..start + per_layer];
                let gate_row = &gate_ple[out_range.clone()];
                profile::gelu_ple(|| math::gelu_mul(gate_row, ple_row, &mut gated[out_range]));
            }
            let gated_t = scratch.gated.get(active, per_layer)?;
            let projected_t = scratch.projected.get(active, embd)?;
            profile::ple_out(|| linear_into(backend, &layer.projection, gated_t, projected_t))?;
            let projected = scratch.projected.get_f32_mut(active, embd)?;
            rms_rows(projected, embd, Some(&layer.post_norm), s.rms_epsilon);
            for (a, b) in x.iter_mut().zip(&*projected) {
                *a = (*a + *b) * layer.scale;
            }
        }
        cache.commit_batch(batch);

        if let Some((all_logits, all_hidden)) = outputs {
            // Hidden pós-norma final para o assistant MTP, como na referência.
            let mut normalized = x;
            rms_rows(
                &mut normalized,
                embd,
                Some(&self.output_norm),
                s.rms_epsilon,
            );
            all_hidden.extend_from_slice(&normalized);
            let input = Tensor::from_f32(Shape::new(vec![active, embd]), normalized)?;
            let mut output = Tensor::zeros_f32(Shape::new(vec![active, s.n_vocab]))?;
            backend.mat_mul(
                self.output.as_ref().unwrap_or(&self.embedding),
                &input,
                &mut output,
            )?;
            if c.softcap > 0.0 {
                let values = output
                    .as_f32_mut()
                    .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
                for row in values.chunks_exact_mut(s.n_vocab) {
                    math::softcap(row, c.softcap);
                }
            }
            all_logits.extend(
                output
                    .into_f32()
                    .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?,
            );
        } else if let Some(logits) = logits {
            let last_row = (active - 1) * embd;
            let mut last = x[last_row..last_row + embd].to_vec();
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
                math::softcap(values, c.softcap);
            }
        }
        Ok(())
    }
}
