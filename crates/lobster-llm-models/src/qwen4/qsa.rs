//! Camada de atenção completa QSA do Qwen4 (Fase B2).
//!
//! A query e o gate por cabeça vêm intercalados em `attn_q` (cada cabeça tem
//! `[q | gate]` de `head_dim` valores), Q e K recebem RMSNorm por cabeça e
//! IMRoPE por seções; a atenção usa GQA 16/2 e o indexador QSA escolhe as
//! células atendidas (blocos de `compress_ratio` + cauda incompleta).

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::cache::Qwen4Cache;
use super::math;
use super::qsa_cache::QsaCache;

mod attention;
mod batch;
mod imrope;
mod indexer;
mod load;

use indexer::Indexer;
pub(crate) use indexer::IndexerWeights;

/// Gera a tabela de fatores IMRoPE `[cos[0..half], sin[0..half]]` para o
/// kernel tabular parcial do plano Vulkan.
///
/// Erros: `rope_dim` ímpar/zero, `theta` inválido ou seções que excedem `usize`.
pub(crate) fn imrope_table(
    rope_dim: usize,
    sections: [usize; 4],
    positions: [usize; 4],
    theta: f32,
) -> Result<Vec<f32>, ModelError> {
    imrope::table(rope_dim, sections, positions, theta)
}

/// Camada de atenção completa (QSA) de um bloco do tronco Qwen4.
pub struct QsaLayer {
    pub(super) layer: usize,
    pub(super) n_embd: usize,
    pub(super) n_heads: usize,
    pub(super) n_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) rope_dim: usize,
    pub(super) rope_sections: [usize; 4],
    pub(super) rope_theta: f32,
    pub(super) rms_epsilon: f32,
    pub(super) q: Tensor,
    pub(super) k: Tensor,
    pub(super) v: Tensor,
    pub(super) output: Tensor,
    pub(super) q_norm: Vec<f32>,
    pub(super) k_norm: Vec<f32>,
    /// As mesmas gamas como tensores F32 `[head_dim]` para o plano Vulkan.
    pub(super) q_norm_tensor: Tensor,
    pub(super) k_norm_tensor: Tensor,
    pub(super) indexer: Indexer,
}

impl std::fmt::Debug for QsaLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QsaLayer")
            .field("layer", &self.layer)
            .field("n_embd", &self.n_embd)
            .field("n_heads", &self.n_heads)
            .field("n_kv_heads", &self.n_kv_heads)
            .field("head_dim", &self.head_dim)
            .finish_non_exhaustive()
    }
}

// Produto matriz-vetor devolvendo o vetor F32 de saída.
fn linear(
    backend: &dyn Backend,
    weight: &Tensor,
    input: &Tensor,
    rows: usize,
) -> Result<Vec<f32>, ModelError> {
    let mut output = Tensor::zeros_f32(Shape::new(vec![rows]))?;
    backend.mat_vec(weight, input, &mut output)?;
    let data = output
        .as_f32()
        .ok_or(ModelError::InvalidConfig("projeção QSA deve ser F32"))?;
    Ok(data.to_vec())
}

impl QsaLayer {
    /// Índice da camada no tronco.
    #[must_use]
    pub fn layer(&self) -> usize {
        self.layer
    }

    /// Dimensão do embedding.
    #[must_use]
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// Acrescenta as projeções da camada (`q`, `k`, `v`, saída e indexador) à
    /// lista de pesos lineares pré-carregados na carga.
    pub(crate) fn push_linear_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        out.push(&self.q);
        out.push(&self.k);
        out.push(&self.v);
        out.push(&self.output);
        self.indexer.push_linear_weights(out);
    }

    /// Acrescenta os pesos que o plano Vulkan resolve nesta camada: as
    /// projeções lineares e as gamas das normas de Q e K.
    pub(crate) fn push_plan_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        self.push_linear_weights(out);
        out.push(&self.q_norm_tensor);
        out.push(&self.k_norm_tensor);
        self.indexer.push_plan_weights(out);
    }

    /// Executa um token na camada QSA com seleção do indexador.
    ///
    /// `input` tem `n_embd` valores F32; a posição é `cache.len()`. O token é
    /// gravado no cache (K/V e chave do indexador) e a atenção atende apenas
    /// as células escolhidas pelo indexador (blocos completos melhores mais a
    /// cauda incompleta). Devolve a projeção de saída `[n_embd]`; não avança
    /// `cache.len()` (o chamador avança após o token inteiro). Erros:
    /// dimensão de entrada, cache incompatível/cheio ou erro do backend.
    pub fn forward_token(
        &self,
        backend: &dyn Backend,
        input: &[f32],
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        self.forward_impl(backend, input, cache, true)
    }

    // Variante densa: atende todas as posições `0..=position` sem o indexador.
    #[cfg(test)]
    pub(crate) fn forward_dense_token(
        &self,
        backend: &dyn Backend,
        input: &[f32],
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        self.forward_impl(backend, input, cache, false)
    }

    /// Executa um lote de tokens em sequência na camada QSA com o indexador.
    ///
    /// `inputs` tem `n_tokens * n_embd` valores F32 em ordem; o resultado tem
    /// a mesma forma e equivale a repetir [`Self::forward_token`] avançando o
    /// cache entre os tokens. O cache **não** avança sozinho (use
    /// [`Qwen4Cache::advance_by`]). Erros: lote vazio ou forma inválida,
    /// capacidade insuficiente, cache incompatível ou erro do backend.
    pub fn forward_batch(
        &self,
        backend: &dyn Backend,
        inputs: &[f32],
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        if inputs.is_empty() || inputs.len() % self.n_embd != 0 {
            return Err(ModelError::InvalidConfig("lote QSA com dimensão inválida"));
        }
        self.forward_batch_impl(backend, inputs, cache, true)
    }

    // Variante densa do lote, sem o indexador (usada pelos testes).
    #[cfg(test)]
    pub(crate) fn forward_dense_batch(
        &self,
        backend: &dyn Backend,
        inputs: &[f32],
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        if inputs.is_empty() || inputs.len() % self.n_embd != 0 {
            return Err(ModelError::InvalidConfig("lote QSA com dimensão inválida"));
        }
        self.forward_batch_impl(backend, inputs, cache, false)
    }

    /// Executa um token usando diretamente um cache QSA e uma posição explícita.
    ///
    /// Usado pela camada MTP, que tem cache e comprimento próprios fora do
    /// cache híbrido do tronco. Valida dimensões e posição antes de escrever.
    /// Erros: dimensão de entrada, cache incompatível/cheio ou backend.
    pub(crate) fn forward_cached(
        &self,
        backend: &dyn Backend,
        input: &[f32],
        layer_cache: &mut QsaCache,
        position: usize,
        capacity: usize,
        use_indexer: bool,
    ) -> Result<Vec<f32>, ModelError> {
        if input.len() != self.n_embd {
            return Err(ModelError::InvalidConfig(
                "entrada QSA com dimensão inválida",
            ));
        }
        if position >= capacity || layer_cache.capacity() != capacity {
            return Err(ModelError::ContextLengthExceeded { capacity });
        }
        if layer_cache.n_kv_heads() != self.n_kv_heads
            || layer_cache.head_dim() != self.head_dim
            || layer_cache.indexer_dim() != self.indexer.dim()
            || layer_cache.kpool() != self.indexer.kpool()
        {
            return Err(ModelError::CacheMismatch);
        }
        let projection_timer = super::profile::Timer::start(super::profile::Section::AttnProj);
        let input_tensor = Tensor::from_f32(Shape::new(vec![self.n_embd]), input.to_vec())?;
        let head_dim = self.head_dim;
        let q_config_heads = self.n_heads;

        // Projeções Q (com gate intercalado por cabeça), K e V.
        let q_full = linear(
            backend,
            &self.q,
            &input_tensor,
            2 * head_dim * q_config_heads,
        )?;
        let kv_rows = self.n_kv_heads * head_dim;
        let mut k = linear(backend, &self.k, &input_tensor, kv_rows)?;
        let v = linear(backend, &self.v, &input_tensor, kv_rows)?;
        let mut q = vec![0.0f32; q_config_heads * head_dim];
        let mut gate = vec![0.0f32; q_config_heads * head_dim];
        for head in 0..q_config_heads {
            let source = head * 2 * head_dim;
            q[head * head_dim..(head + 1) * head_dim]
                .copy_from_slice(&q_full[source..source + head_dim]);
            gate[head * head_dim..(head + 1) * head_dim]
                .copy_from_slice(&q_full[source + head_dim..source + 2 * head_dim]);
        }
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

        drop(projection_timer);
        layer_cache.write_kv(position, &k, &v)?;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attended = if use_indexer {
            let index_timer = super::profile::Timer::start(super::profile::Section::AttnIndex);
            self.indexer
                .write_keys(backend, &input_tensor, position, layer_cache)?;
            let selected =
                self.indexer
                    .select_cells(backend, &input_tensor, position, layer_cache)?;
            drop(index_timer);
            let core_timer = super::profile::Timer::start(super::profile::Section::AttnCore);
            let attended = attention::selected(&q, layer_cache, &selected, q_config_heads, scale)?;
            drop(core_timer);
            attended
        } else {
            attention::dense(
                backend,
                &q,
                layer_cache,
                position + 1,
                q_config_heads,
                scale,
            )?
        };
        for (slot, &gate_value) in attended.iter_mut().zip(&gate) {
            *slot *= math::sigmoid(gate_value);
        }
        let gated = Tensor::from_f32(Shape::new(vec![q_config_heads * head_dim]), attended)?;
        linear(backend, &self.output, &gated, self.n_embd)
    }

    // Corpo comum dos forwards por token sobre o cache híbrido do tronco.
    fn forward_impl(
        &self,
        backend: &dyn Backend,
        input: &[f32],
        cache: &mut Qwen4Cache,
        use_indexer: bool,
    ) -> Result<Vec<f32>, ModelError> {
        if input.len() != self.n_embd {
            return Err(ModelError::InvalidConfig(
                "entrada QSA com dimensão inválida",
            ));
        }
        let position = cache.position();
        let capacity = cache.capacity();
        if position >= capacity {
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
        self.forward_cached(backend, input, layer_cache, position, capacity, use_indexer)
    }
}
