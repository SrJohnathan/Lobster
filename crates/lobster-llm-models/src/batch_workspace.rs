//! Buffers temporários reutilizados no forward em lote (prefill).

use lobster_core_tensor::{Shape, Tensor};

use crate::config::LlamaConfig;
use crate::error::ModelError;

/// Ativações intermediárias de um lote de `T` tokens, todas em F32.
pub(crate) struct BatchWorkspace {
    /// Estado residual `[T, n_embd]`.
    pub(crate) x: Tensor,
    /// Saída da projeção linear `[T, n_embd]`.
    pub(crate) projected: Tensor,
    /// Saída normalizada `[T, n_embd]`.
    pub(crate) norm: Tensor,
    /// Query `[T, q_dim]` (alterna para `[T, n_heads, head_dim]`).
    pub(crate) q: Tensor,
    /// Chave `[T, kv_dim]` (alterna para `[T, n_kv_heads, head_dim]`).
    pub(crate) k: Tensor,
    /// Valor `[T, kv_dim]` (alterna para `[T, n_kv_heads, head_dim]`).
    pub(crate) v: Tensor,
    /// Saída da atenção `[T, q_dim]` (alterna para `[T, n_heads, head_dim]`).
    pub(crate) attn_out: Tensor,
    /// Gate da FFN `[T, n_ffn]`.
    pub(crate) gate: Tensor,
    /// Up da FFN `[T, n_ffn]`.
    pub(crate) up: Tensor,
    /// Saída do SwiGLU `[T, n_ffn]`.
    pub(crate) ffn: Tensor,
}

impl BatchWorkspace {
    /// Aloca todos os buffers do lote para a configuração informada.
    pub(crate) fn new(config: &LlamaConfig, batch: usize) -> Result<Self, ModelError> {
        let embd = || Shape::new(vec![batch, config.n_embd]);
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;
        Ok(Self {
            x: Tensor::zeros_f32(embd())?,
            projected: Tensor::zeros_f32(embd())?,
            norm: Tensor::zeros_f32(embd())?,
            q: Tensor::zeros_f32(Shape::new(vec![batch, q_dim]))?,
            k: Tensor::zeros_f32(Shape::new(vec![batch, kv_dim]))?,
            v: Tensor::zeros_f32(Shape::new(vec![batch, kv_dim]))?,
            attn_out: Tensor::zeros_f32(Shape::new(vec![batch, q_dim]))?,
            gate: Tensor::zeros_f32(Shape::new(vec![batch, config.n_ffn]))?,
            up: Tensor::zeros_f32(Shape::new(vec![batch, config.n_ffn]))?,
            ffn: Tensor::zeros_f32(Shape::new(vec![batch, config.n_ffn]))?,
        })
    }
}
