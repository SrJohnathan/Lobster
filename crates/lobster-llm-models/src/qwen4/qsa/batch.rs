//! Caminho em lote da camada QSA (prefill).
//!
//! As projeções Q/K/V, as projeções do indexador e a projeção de saída viram
//! `mat_mul` sobre o lote inteiro. Deinterleave, normas, RoPE, escrita no
//! cache, seleção do indexador e atenção continuam por token, na ordem do
//! lote, porque a posição e as células atendidas mudam a cada token.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::super::cache::Qwen4Cache;
use super::super::math;
use super::{QsaLayer, attention};

// Projeta `[rows, n_embd]` sobre um lote `[n_tokens, n_embd]` em ordem de linha.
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
        .ok_or(ModelError::InvalidConfig("projeção QSA deve ser F32"))?;
    Ok(data.to_vec())
}

impl QsaLayer {
    /// Processa `inputs.len() / n_embd` tokens em lote na camada QSA.
    ///
    /// `inputs` tem `n_tokens * n_embd` valores F32 em ordem; as posições
    /// começam em `cache.position()`. O resultado equivale a repetir o passo
    /// por token, com o indexador quando `use_indexer` é verdadeiro. Erros:
    /// dimensão inválida, cache incompatível/cheio ou erro do backend.
    pub(super) fn forward_batch_impl(
        &self,
        backend: &dyn Backend,
        inputs: &[f32],
        cache: &mut Qwen4Cache,
        use_indexer: bool,
    ) -> Result<Vec<f32>, ModelError> {
        if inputs.is_empty() || inputs.len() % self.n_embd != 0 {
            return Err(ModelError::InvalidConfig("lote QSA com dimensão inválida"));
        }
        let position0 = cache.position();
        let capacity = cache.capacity();
        let end = position0
            .checked_add(inputs.len() / self.n_embd)
            .ok_or(ModelError::InvalidConfig("posição do cache excede usize"))?;
        if end > capacity {
            return Err(ModelError::ContextLengthExceeded { capacity });
        }
        let expected = (
            self.n_kv_heads,
            self.head_dim,
            self.indexer.dim(),
            self.indexer.kpool(),
        );
        if cache.dimensions() != expected {
            return Err(ModelError::CacheMismatch);
        }
        let layer_cache = cache.qsa_mut(self.layer)?;
        self.forward_batch_cached(
            backend,
            inputs,
            layer_cache,
            position0,
            capacity,
            use_indexer,
        )
    }

    /// Executa um lote em um cache QSA e posição iniciais explícitos.
    ///
    /// Usado pela camada MTP, com cache próprio fora do cache do tronco.
    /// Erros: forma inválida, capacidade insuficiente, cache incompatível ou
    /// erro do backend.
    pub(crate) fn forward_batch_cached(
        &self,
        backend: &dyn Backend,
        inputs: &[f32],
        layer_cache: &mut super::super::qsa_cache::QsaCache,
        position0: usize,
        capacity: usize,
        use_indexer: bool,
    ) -> Result<Vec<f32>, ModelError> {
        if inputs.is_empty() || inputs.len() % self.n_embd != 0 {
            return Err(ModelError::InvalidConfig("lote QSA com dimensão inválida"));
        }
        let n_tokens = inputs.len() / self.n_embd;
        let end = position0
            .checked_add(n_tokens)
            .ok_or(ModelError::InvalidConfig("posição do cache excede usize"))?;
        if end > capacity || layer_cache.capacity() != capacity {
            return Err(ModelError::ContextLengthExceeded { capacity });
        }
        if layer_cache.n_kv_heads() != self.n_kv_heads
            || layer_cache.head_dim() != self.head_dim
            || layer_cache.indexer_dim() != self.indexer.dim()
            || layer_cache.kpool() != self.indexer.kpool()
        {
            return Err(ModelError::CacheMismatch);
        }
        let head_dim = self.head_dim;
        let q_heads = self.n_heads;
        let kv_rows = self.n_kv_heads * head_dim;
        let q_rows = 2 * head_dim * q_heads;
        let head_values = q_heads * head_dim;
        let index_dim = self.indexer.dim();
        let index_query_len = self.indexer.query_len();
        let input = Tensor::from_f32(Shape::new(vec![n_tokens, self.n_embd]), inputs.to_vec())?;
        let projection_timer =
            super::super::profile::Timer::start(super::super::profile::Section::AttnProj);
        let q_full = project(backend, &self.q, &input, n_tokens, q_rows)?;
        let k_all = project(backend, &self.k, &input, n_tokens, kv_rows)?;
        let v_all = project(backend, &self.v, &input, n_tokens, kv_rows)?;
        let (index_keys, index_queries) = if use_indexer {
            (
                self.indexer.project_keys_batch(backend, &input, n_tokens)?,
                self.indexer
                    .project_queries_batch(backend, &input, n_tokens)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        drop(projection_timer);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut gated_outputs = vec![0.0f32; n_tokens * head_values];
        let mut q = vec![0.0f32; head_values];
        let mut gate = vec![0.0f32; head_values];
        for token in 0..n_tokens {
            let position = position0 + token;
            let full = &q_full[token * q_rows..(token + 1) * q_rows];
            for head in 0..q_heads {
                let source = head * 2 * head_dim;
                let target = head * head_dim;
                q[target..target + head_dim].copy_from_slice(&full[source..source + head_dim]);
                gate[target..target + head_dim]
                    .copy_from_slice(&full[source + head_dim..source + 2 * head_dim]);
            }
            let mut k = k_all[token * kv_rows..(token + 1) * kv_rows].to_vec();
            let v = &v_all[token * kv_rows..(token + 1) * kv_rows];
            math::rms_norm_heads_in_place(&mut q, head_dim, &self.q_norm, self.rms_epsilon);
            math::rms_norm_heads_in_place(&mut k, head_dim, &self.k_norm, self.rms_epsilon);
            let positions = [position; 4];
            math::rope_imrope(
                &mut q,
                head_dim,
                self.rope_dim,
                self.rope_sections,
                positions,
                self.rope_theta,
            );
            math::rope_imrope(
                &mut k,
                head_dim,
                self.rope_dim,
                self.rope_sections,
                positions,
                self.rope_theta,
            );
            layer_cache.write_kv(position, &k, v)?;
            let attended = if use_indexer {
                let index_timer =
                    super::super::profile::Timer::start(super::super::profile::Section::AttnIndex);
                let raw = &index_keys[token * index_dim..(token + 1) * index_dim];
                self.indexer.record_key(position, raw, layer_cache)?;
                let query_start = token * index_query_len;
                let mut query = index_queries[query_start..query_start + index_query_len].to_vec();
                let selected =
                    self.indexer
                        .select_cells_from_query(&mut query, position, layer_cache)?;
                drop(index_timer);
                let core_timer =
                    super::super::profile::Timer::start(super::super::profile::Section::AttnCore);
                let attended = attention::selected(&q, layer_cache, &selected, q_heads, scale)?;
                drop(core_timer);
                attended
            } else {
                attention::dense(backend, &q, layer_cache, position + 1, q_heads, scale)?
            };
            let out = &mut gated_outputs[token * head_values..(token + 1) * head_values];
            for ((slot, &value), &gate_value) in out.iter_mut().zip(&attended).zip(&gate) {
                *slot = value * math::sigmoid(gate_value);
            }
        }
        let gated = Tensor::from_f32(Shape::new(vec![n_tokens, head_values]), gated_outputs)?;
        let mut output = Tensor::zeros_f32(Shape::new(vec![n_tokens, self.n_embd]))?;
        backend.mat_mul(&self.output, &gated, &mut output)?;
        let data = output
            .as_f32()
            .ok_or(ModelError::InvalidConfig("saída QSA deve ser F32"))?;
        Ok(data.to_vec())
    }
}
