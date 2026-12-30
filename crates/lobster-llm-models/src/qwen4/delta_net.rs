//! Camada de atenção linear (delta net) do Qwen4 (Fase B3).
//!
//! Cada camada linear projeta `[q | k | v]` e o gate `z`, aplica conv causal
//! depthwise com histórico, L2 norm em Q/K, recorrência delta net com gate de
//! decaimento e beta, RMSNorm com gate sigmoide e projeção `ssm_out`.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::cache::Qwen4Cache;
use super::delta_cache::DeltaCache;
use super::math;

mod batch;
mod load;
mod steps;

/// Projeções `qkv` e `z`, combinadas (`attn_qkv_gate`) ou separadas.
pub(crate) enum QkvzWeights {
    /// `[qkv | z]` em uma matriz `[channels + value_dim, n_embd]`.
    Merged(Tensor),
    /// Matrizes separadas `attn_qkv` e `attn_gate`.
    Separate { qkv: Tensor, gate: Tensor },
}

/// Projeções `beta` e `alpha`, combinadas (`ssm_beta_alpha`) ou separadas.
pub(crate) enum BetaAlphaWeights {
    /// `[beta | alpha]` em uma matriz `[2 * n_v_heads, n_embd]`.
    Merged(Tensor),
    /// Matrizes separadas `ssm_beta` e `ssm_alpha`.
    Separate { beta: Tensor, alpha: Tensor },
}

/// Camada de atenção linear (delta net) de um bloco do tronco Qwen4.
pub struct DeltaNetLayer {
    pub(super) layer: usize,
    pub(super) n_embd: usize,
    pub(super) conv_kernel: usize,
    pub(super) head_dim: usize,
    pub(super) n_k_heads: usize,
    pub(super) n_v_heads: usize,
    pub(super) rms_epsilon: f32,
    pub(super) key_dim: usize,
    pub(super) value_dim: usize,
    pub(super) channels: usize,
    pub(super) qkvz: QkvzWeights,
    pub(super) beta_alpha: BetaAlphaWeights,
    /// Kernel da conv causal `[channels * conv_kernel]` (`c * conv_kernel + k`).
    pub(super) conv1d: Vec<f32>,
    pub(super) dt: Vec<f32>,
    pub(super) ssm_a: Vec<f32>,
    pub(super) norm: Vec<f32>,
    /// Os mesmos vetores escalares como tensores F32 para o plano Vulkan.
    conv_tensor: Tensor,
    dt_tensor: Tensor,
    ssm_a_tensor: Tensor,
    norm_tensor: Tensor,
    /// Projeção de saída `[n_embd, value_dim]`.
    pub(super) output: Tensor,
}

impl std::fmt::Debug for DeltaNetLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeltaNetLayer")
            .field("layer", &self.layer)
            .field("n_embd", &self.n_embd)
            .field("conv_kernel", &self.conv_kernel)
            .field("head_dim", &self.head_dim)
            .field("n_k_heads", &self.n_k_heads)
            .field("n_v_heads", &self.n_v_heads)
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
        .ok_or(ModelError::InvalidConfig("projeção delta net deve ser F32"))?;
    Ok(data.to_vec())
}

impl DeltaNetLayer {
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

    /// Acrescenta as projeções da camada (`qkv`/`z`, `beta`/`alpha` e saída) à
    /// lista de pesos lineares pré-carregados na carga.
    pub(crate) fn push_linear_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        match &self.qkvz {
            QkvzWeights::Merged(weight) => out.push(weight),
            QkvzWeights::Separate { qkv, gate } => {
                out.push(qkv);
                out.push(gate);
            }
        }
        match &self.beta_alpha {
            BetaAlphaWeights::Merged(weight) => out.push(weight),
            BetaAlphaWeights::Separate { beta, alpha } => {
                out.push(beta);
                out.push(alpha);
            }
        }
        out.push(&self.output);
    }

    /// Acrescenta os pesos que o plano Vulkan resolve nesta camada: projeções
    /// `qkv`/`z`, `beta`/`alpha` e saída, mais os vetores escalares da conv,
    /// `dt`, `ssm_a` e da norma com gate.
    pub(crate) fn push_plan_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        self.push_linear_weights(out);
        out.push(&self.conv_tensor);
        out.push(&self.dt_tensor);
        out.push(&self.ssm_a_tensor);
        out.push(&self.norm_tensor);
    }

    /// Kernel da conv causal como vetor F32 `[channels * conv_kernel]`.
    pub(crate) fn conv_weight(&self) -> &Tensor {
        &self.conv_tensor
    }

    /// Viés `dt` como vetor F32 `[n_v_heads]`.
    pub(crate) fn dt_tensor(&self) -> &Tensor {
        &self.dt_tensor
    }

    /// Decaimento `ssm_a` como vetor F32 `[n_v_heads]`.
    pub(crate) fn ssm_a_tensor(&self) -> &Tensor {
        &self.ssm_a_tensor
    }

    /// Gama da norma com gate como vetor F32 `[head_dim]`.
    pub(crate) fn norm_tensor(&self) -> &Tensor {
        &self.norm_tensor
    }

    /// Executa um token na camada delta net.
    ///
    /// `input` tem `n_embd` valores F32; a posição é `cache.len()`. Atualiza
    /// o histórico da conv e o estado recorrente da camada e devolve a saída
    /// `[n_embd]`; não avança `cache.len()` (o chamador avança após o token
    /// inteiro). Erros: dimensão de entrada, cache incompatível/cheio ou erro
    /// do backend.
    pub fn forward_token(
        &self,
        backend: &dyn Backend,
        input: &[f32],
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        if input.len() != self.n_embd {
            return Err(ModelError::InvalidConfig(
                "entrada delta net com dimensão inválida",
            ));
        }
        self.forward_impl(backend, None, input, 1, cache)
    }

    /// Executa um token com os produtos densos grandes em `gpu` (caminho
    /// híbrido); `backend` faz a conv, as normas, a recorrência e `beta`/`alpha`.
    ///
    /// `gpu` é `None` no caminho só-CPU; quando presente, `qkv`/`z` e `output`
    /// rodam nele e o resultado é igual ao de [`Self::forward_token`].
    pub(crate) fn forward_token_with_gpu(
        &self,
        backend: &dyn Backend,
        gpu: Option<&dyn Backend>,
        input: &[f32],
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        if input.len() != self.n_embd {
            return Err(ModelError::InvalidConfig(
                "entrada delta net com dimensão inválida",
            ));
        }
        self.forward_impl(backend, gpu, input, 1, cache)
    }

    /// Executa um lote de tokens em sequência na camada delta net.
    ///
    /// `inputs` tem `n_tokens * n_embd` valores F32 (tokens em ordem). O
    /// resultado tem a mesma forma e equivale a repetir [`Self::forward_token`]
    /// avançando o cache entre os tokens; o estado e o histórico da conv ficam
    /// gravados no cache, que **não** avança sozinho (use
    /// [`Qwen4Cache::advance_by`]). Erros: lote vazio ou forma inválida,
    /// capacidade insuficiente, cache incompatível ou erro do backend.
    pub fn forward_batch(
        &self,
        backend: &dyn Backend,
        inputs: &[f32],
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        if inputs.is_empty() || inputs.len() % self.n_embd != 0 {
            return Err(ModelError::InvalidConfig(
                "lote delta net com dimensão inválida",
            ));
        }
        self.forward_impl(backend, None, inputs, inputs.len() / self.n_embd, cache)
    }

    // Corpo comum: valida o cache e processa os tokens em ordem. O lote (n > 1)
    // fica todo em `backend`; a GPU só entra no passo de um token.
    fn forward_impl(
        &self,
        backend: &dyn Backend,
        gpu: Option<&dyn Backend>,
        tokens: &[f32],
        n_tokens: usize,
        cache: &mut Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        let capacity = cache.capacity();
        let end = cache
            .position()
            .checked_add(n_tokens)
            .ok_or(ModelError::InvalidConfig("posição do cache excede usize"))?;
        if end > capacity {
            return Err(ModelError::ContextLengthExceeded { capacity });
        }
        if cache.delta_dimensions() != self.dimensions() {
            return Err(ModelError::CacheMismatch);
        }
        let layer_cache = cache.delta_mut(self.layer)?;
        if n_tokens > 1 {
            return self.forward_batch_impl(backend, tokens, n_tokens, layer_cache);
        }
        let mut outputs = Vec::with_capacity(n_tokens * self.n_embd);
        for token in 0..n_tokens {
            let input = &tokens[token * self.n_embd..(token + 1) * self.n_embd];
            let output = self.forward_one(backend, gpu, input, layer_cache)?;
            outputs.extend_from_slice(&output);
        }
        Ok(outputs)
    }

    // Projeta um token, atualiza conv e estado e devolve a saída da camada.
    // `gpu` decide quem roda as projeções grandes (`qkv`/`z` e `output`).
    fn forward_one(
        &self,
        backend: &dyn Backend,
        gpu: Option<&dyn Backend>,
        input: &[f32],
        layer_cache: &mut DeltaCache,
    ) -> Result<Vec<f32>, ModelError> {
        let dense_backend = gpu.unwrap_or(backend);
        let input_tensor = Tensor::from_f32(Shape::new(vec![self.n_embd]), input.to_vec())?;
        let (qkv, z) = match &self.qkvz {
            QkvzWeights::Merged(weight) => {
                let all = linear(
                    dense_backend,
                    weight,
                    &input_tensor,
                    self.channels + self.value_dim,
                )?;
                let (qkv, z) = all.split_at(self.channels);
                (qkv.to_vec(), z.to_vec())
            }
            QkvzWeights::Separate { qkv, gate } => (
                linear(dense_backend, qkv, &input_tensor, self.channels)?,
                linear(dense_backend, gate, &input_tensor, self.value_dim)?,
            ),
        };
        let (beta_raw, alpha_raw) = match &self.beta_alpha {
            BetaAlphaWeights::Merged(weight) => {
                let all = linear(backend, weight, &input_tensor, 2 * self.n_v_heads)?;
                let (beta, alpha) = all.split_at(self.n_v_heads);
                (beta.to_vec(), alpha.to_vec())
            }
            BetaAlphaWeights::Separate { beta, alpha } => (
                linear(backend, beta, &input_tensor, self.n_v_heads)?,
                linear(backend, alpha, &input_tensor, self.n_v_heads)?,
            ),
        };
        let mut recurrent = vec![0.0f32; self.value_dim];
        let (history, state) = layer_cache.parts_mut();
        self.token_step(
            history,
            state,
            &qkv,
            &z,
            &beta_raw,
            &alpha_raw,
            &mut recurrent,
        );
        let gated = Tensor::from_f32(Shape::new(vec![self.value_dim]), recurrent)?;
        linear(dense_backend, &self.output, &gated, self.n_embd)
    }

    // Aplica conv causal, normas, recorrência e norma com gate a um token.
    //
    // `qkv` tem `channels` valores, `z`/`out` têm `value_dim`, `beta_raw` e
    // `alpha_raw` têm `n_v_heads`; atualiza `history`/`state` e escreve a
    // saída já com a norma com gate em `out`.
    #[allow(clippy::too_many_arguments)]
    fn token_step(
        &self,
        history: &mut [f32],
        state: &mut [f32],
        qkv: &[f32],
        z: &[f32],
        beta_raw: &[f32],
        alpha_raw: &[f32],
        out: &mut [f32],
    ) {
        let mut conv_out = vec![0.0f32; self.channels];
        steps::conv_step(
            history,
            self.channels,
            self.conv_kernel,
            &self.conv1d,
            qkv,
            &mut conv_out,
        );
        let mut q = conv_out[..self.key_dim].to_vec();
        let mut k = conv_out[self.key_dim..2 * self.key_dim].to_vec();
        let v = &conv_out[2 * self.key_dim..];
        steps::l2_norm_heads(&mut q, self.head_dim, self.rms_epsilon);
        steps::l2_norm_heads(&mut k, self.head_dim, self.rms_epsilon);
        // beta = sigmoid(projeção); gate = softplus(alpha + dt) * ssm_a.
        let mut beta = vec![0.0f32; self.n_v_heads];
        let mut gate = vec![0.0f32; self.n_v_heads];
        for head in 0..self.n_v_heads {
            beta[head] = math::sigmoid(beta_raw[head]);
            gate[head] = steps::softplus(alpha_raw[head] + self.dt[head]) * self.ssm_a[head];
        }
        steps::delta_recurrence(
            state,
            &q,
            &k,
            v,
            &gate,
            &beta,
            self.n_k_heads,
            self.head_dim,
            out,
        );
        steps::gated_norm_heads(out, z, &self.norm, self.head_dim, self.rms_epsilon);
    }

    // Dimensões do cache esperadas por esta camada.
    fn dimensions(&self) -> (usize, usize, usize, usize) {
        (
            self.conv_kernel,
            self.channels,
            self.n_v_heads,
            self.head_dim,
        )
    }
}
