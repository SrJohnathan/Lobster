//! Camada PLE (embeddings por n-grama) do Qwen4 (Fase B4).
//!
//! A camada escolhe uma linha da tabela PLE compartilhada por cabeça do hash
//! de n-grama, projeta a chave e o valor, mistura os fluxos residuais com um
//! gate sigmoide, aplica norma agrupada e uma conv causal dilatada e devolve as
//! hyper-connections atualizadas (`hidden + gated + conv`), como
//! `build_ple` do llama.cpp.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::cache::Qwen4Cache;
use super::config::{PleConfig, Qwen4Config};
use super::math;
use super::ple_cache::PleCache;

mod batch;
pub(crate) mod hash;
mod load;
mod steps;

/// Camada PLE aplicada a uma camada linear do tronco.
pub struct PleLayer {
    layer: usize,
    n_embd: usize,
    hc: usize,
    head_dim: usize,
    n_heads: usize,
    ngram_size: usize,
    conv_kernel: usize,
    epsilon: f32,
    config: PleConfig,
    /// Tabela compartilhada `[linhas, head_dim]`, densa ou quantizada.
    table: Tensor,
    /// Projeção da chave `[hc * n_embd, n_embd]`.
    key: Tensor,
    /// Projeção do valor `[n_embd, n_embd]`.
    value: Tensor,
    /// Gamas agrupadas `[hc * n_embd]` no layout por fluxo.
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// Kernel da conv dilatada `[hc * n_embd, 1, conv_kernel]` achatado.
    conv1d: Vec<f32>,
}

impl std::fmt::Debug for PleLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleLayer")
            .field("layer", &self.layer)
            .field("n_embd", &self.n_embd)
            .field("hc", &self.hc)
            .field("n_heads", &self.n_heads)
            .field("ngram_size", &self.ngram_size)
            .field("conv_kernel", &self.conv_kernel)
            .finish_non_exhaustive()
    }
}

impl PleLayer {
    /// Monta e valida a camada PLE a partir dos tensores e parâmetros.
    ///
    /// `config.hc_count`, `config.n_embd` e a configuração PLE definem as
    /// dimensões esperadas; `table` é a tabela compartilhada, `key` e `value`
    /// as projeções, e os três vetores de gama têm `hc * n_embd` valores.
    ///
    /// # Errors
    ///
    /// Retorna erro para camada diferente da declarada, dimensões
    /// incompatíveis, kernel da conv com tamanho inválido ou pesos não
    /// finitos.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        layer: usize,
        config: &Qwen4Config,
        ple: PleConfig,
        table: Tensor,
        key: Tensor,
        value: Tensor,
        norm_key: Vec<f32>,
        norm_query: Vec<f32>,
        norm_conv: Vec<f32>,
        conv1d: Vec<f32>,
    ) -> Result<Self, ModelError> {
        let n_embd = config.n_embd;
        let hc = config.hc_count;
        let hc_dim = hc
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão PLE excede usize"))?;
        if ple.layer != layer || !config.is_ple(layer) {
            return Err(ModelError::InvalidConfig("camada PLE inválida"));
        }
        let table_dims = table.shape().dims().to_vec();
        let shapes_ok = table_dims.len() == 2
            && table_dims[1] == ple.head_dim
            && key.shape().dims() == [hc_dim, n_embd]
            && value.shape().dims() == [n_embd, n_embd];
        let norms_ok = [&norm_key, &norm_query, &norm_conv]
            .iter()
            .all(|gamma| gamma.len() == hc_dim && gamma.iter().all(|v| v.is_finite()));
        let conv_len = hc_dim
            .checked_mul(ple.conv_kernel)
            .ok_or(ModelError::InvalidConfig("kernel da conv PLE excede usize"))?;
        let conv_ok =
            ple.conv_kernel > 0 && conv1d.len() == conv_len && conv1d.iter().all(|v| v.is_finite());
        if !shapes_ok || !norms_ok || !conv_ok || !config.rms_epsilon.is_finite() {
            return Err(ModelError::InvalidConfig("pesos da camada PLE inválidos"));
        }
        Ok(Self {
            layer,
            n_embd,
            hc,
            head_dim: ple.head_dim,
            n_heads: ple.n_heads,
            ngram_size: ple.ngram_size,
            conv_kernel: ple.conv_kernel,
            epsilon: config.rms_epsilon,
            config: ple,
            table,
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
        })
    }

    /// Índice da camada no tronco.
    #[must_use]
    pub fn layer(&self) -> usize {
        self.layer
    }

    /// Acrescenta as projeções `key` e `value` à lista de pesos lineares
    /// pré-carregados na carga (a tabela é só de gather e fica de fora).
    pub(crate) fn push_linear_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        out.push(&self.key);
        out.push(&self.value);
    }

    /// Executa um token na camada PLE.
    ///
    /// `hidden` tem `hc * n_embd` valores F32 no layout por fluxo (as
    /// hyper-connections correntes); `token` é o id que entra no hash. A função
    /// atualiza o histórico da conv e a janela de tokens do cache e devolve as
    /// hyper-connections novas (`hidden + gated + conv`), com a mesma forma. O
    /// cache não avança sozinho.
    ///
    /// # Errors
    ///
    /// Retorna erro para dimensão de entrada inválida, cache incompatível ou
    /// cheio, tabela com linha fora do intervalo ou erro do backend.
    pub fn forward_token(
        &self,
        backend: &dyn Backend,
        hidden: &[f32],
        token: u32,
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        self.forward_impl(backend, hidden, &[token], cache)
    }

    /// Executa um lote de tokens em sequência na camada PLE.
    ///
    /// `hidden` tem `n_tokens * hc * n_embd` valores F32 e `tokens` tem um id
    /// por token. O resultado equivale a repetir [`Self::forward_token`]
    /// avançando o cache entre os tokens; o cache **não** avança sozinho (use
    /// [`Qwen4Cache::advance_by`]).
    ///
    /// # Errors
    ///
    /// Retorna erro para lote vazio, forma inválida, capacidade insuficiente,
    /// cache incompatível ou erro do backend.
    pub fn forward_batch(
        &self,
        backend: &dyn Backend,
        hidden: &[f32],
        tokens: &[u32],
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() || hidden.len() != tokens.len() * self.hc * self.n_embd {
            return Err(ModelError::InvalidConfig("lote PLE com dimensão inválida"));
        }
        self.forward_impl(backend, hidden, tokens, cache)
    }

    // Corpo comum: valida o cache e processa os tokens em ordem.
    fn forward_impl(
        &self,
        backend: &dyn Backend,
        hidden: &[f32],
        tokens: &[u32],
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        let stride = self.hc * self.n_embd;
        if hidden.len() != tokens.len() * stride {
            return Err(ModelError::InvalidConfig("lote PLE com dimensão inválida"));
        }
        let capacity = cache.capacity();
        let end = cache
            .position()
            .checked_add(tokens.len())
            .ok_or(ModelError::InvalidConfig("posição do cache excede usize"))?;
        if end > capacity {
            return Err(ModelError::ContextLengthExceeded { capacity });
        }
        let expected = (self.conv_kernel, self.ngram_size, stride);
        if cache.ple_dimensions() != expected {
            return Err(ModelError::CacheMismatch);
        }
        let layer_cache = cache.ple_mut(self.layer)?;
        if tokens.len() > 1 {
            return self.forward_batch_impl(backend, hidden, tokens, layer_cache);
        }
        let mut outputs = Vec::with_capacity(hidden.len());
        for (index, &token) in tokens.iter().enumerate() {
            let input = &hidden[index * stride..(index + 1) * stride];
            let output = self.forward_one(backend, input, token, layer_cache)?;
            outputs.extend_from_slice(&output);
        }
        Ok(outputs)
    }

    // Aplica hash, gather, projeções, gate, norma e conv a um token.
    fn forward_one(
        &self,
        backend: &dyn Backend,
        hidden: &[f32],
        token: u32,
        layer_cache: &mut PleCache,
    ) -> Result<Vec<f32>, ModelError> {
        let stride = self.hc * self.n_embd;
        let (history, prev) = layer_cache.parts_mut();
        let mut rows = vec![0u32; self.n_heads];
        hash::ngram_rows(token, prev, &self.config, &mut rows)?;
        hash::push_token(prev, token, self.ngram_size - 1);
        let mut embedding = Tensor::zeros_f32(Shape::new(vec![self.n_heads, self.head_dim]))?;
        backend.embedding_batch(&self.table, &rows, &mut embedding)?;
        let embedding = Tensor::from_f32(
            Shape::new(vec![self.n_embd]),
            embedding
                .as_f32()
                .ok_or(ModelError::InvalidConfig("embedding PLE deve ser F32"))?
                .to_vec(),
        )?;
        let key = self.linear(backend, &self.key, &embedding, stride)?;
        let value = self.linear(backend, &self.value, &embedding, self.n_embd)?;
        let mut key_norm = vec![0.0f32; stride];
        let mut query_norm = vec![0.0f32; stride];
        math::grouped_rms_norm(
            &key,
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
            for (slot, &source) in gated[base..base + self.n_embd].iter_mut().zip(&value) {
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

    // Produto matriz-vetor devolvendo o vetor F32 de saída.
    fn linear(
        &self,
        backend: &dyn Backend,
        weight: &Tensor,
        input: &Tensor,
        rows: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let mut output = Tensor::zeros_f32(Shape::new(vec![rows]))?;
        backend.mat_vec(weight, input, &mut output)?;
        let data = output
            .as_f32()
            .ok_or(ModelError::InvalidConfig("projeção PLE deve ser F32"))?;
        Ok(data.to_vec())
    }
}
