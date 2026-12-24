//! Buffers temporários reutilizados durante o forward de um token.

use lobster_core_tensor::{Shape, Tensor};

use crate::config::LlamaConfig;
use crate::error::ModelError;

/// Ativações intermediárias de um passo de decodificação, todas em F32.
///
/// São alocadas uma vez por chamada de `forward` e reutilizadas entre os
/// tokens e camadas; os kernels sobrescrevem o conteúdo a cada uso.
pub(crate) struct Workspace {
    /// Estado residual corrente `x`.
    pub(crate) x: Tensor,
    /// Saída da projeção linear (atenção ou FFN).
    pub(crate) projected: Tensor,
    /// Saída normalizada (RMSNorm).
    pub(crate) norm: Tensor,
    /// Query `[n_heads * head_dim]` (alterna para `[n_heads, head_dim]`).
    pub(crate) q: Tensor,
    /// Chave `[n_kv_heads * head_dim]` (alterna para `[n_kv_heads, head_dim]`).
    pub(crate) k: Tensor,
    /// Valor `[n_kv_heads * head_dim]`.
    pub(crate) v: Tensor,
    /// Saída da atenção `[n_heads * head_dim]` (alterna para `[n_heads, head_dim]`).
    pub(crate) attn_out: Tensor,
    /// Gate da FFN `[n_ffn]`.
    pub(crate) gate: Tensor,
    /// Up da FFN `[n_ffn]`.
    pub(crate) up: Tensor,
    /// Saída do SwiGLU `[n_ffn]`.
    pub(crate) ffn: Tensor,
}

impl Workspace {
    /// Aloca todos os buffers para a configuração informada.
    pub(crate) fn new(config: &LlamaConfig) -> Result<Self, ModelError> {
        let embd = || Shape::new(vec![config.n_embd]);
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;
        Ok(Self {
            x: Tensor::zeros_f32(embd())?,
            projected: Tensor::zeros_f32(embd())?,
            norm: Tensor::zeros_f32(embd())?,
            q: Tensor::zeros_f32(Shape::new(vec![q_dim]))?,
            k: Tensor::zeros_f32(Shape::new(vec![kv_dim]))?,
            v: Tensor::zeros_f32(Shape::new(vec![kv_dim]))?,
            attn_out: Tensor::zeros_f32(Shape::new(vec![q_dim]))?,
            gate: Tensor::zeros_f32(Shape::new(vec![config.n_ffn]))?,
            up: Tensor::zeros_f32(Shape::new(vec![config.n_ffn]))?,
            ffn: Tensor::zeros_f32(Shape::new(vec![config.n_ffn]))?,
        })
    }
}
