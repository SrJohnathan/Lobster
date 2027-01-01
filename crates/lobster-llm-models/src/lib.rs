//! Arquiteturas de modelos e construção das operações (Llama primeiro, Qwen depois).
//!
//! O crate carrega configuração e pesos do GGUF para tensores do Core e monta o
//! forward chamando apenas o contrato [`Backend`](lobster_core_backend::Backend);
//! não escolhe nem instancia backends concretos. Neste estágio, apenas a
//! arquitetura Llama está implementada, com pesos F32/F16 e quantizados
//! (Q8_0, Q4_0, Q4_K e Q6_K), forward incremental e prefill em lote.

mod batch_workspace;
mod config;
mod device_forward;
mod embeddings;
mod error;
mod gemma4;
mod kv_cache;
mod llama;
pub mod moe;
mod prefill;
pub mod qwen4;
mod weights;
mod workspace;

pub use config::{Architecture, LlamaConfig};
pub use error::ModelError;
pub use gemma4::{
    Gemma4Cache, Gemma4Config, Gemma4Model, Gemma4MtpWorkspace,
    profile_enable as gemma4_profile_enable, profile_take as gemma4_profile_take,
};
pub use kv_cache::{KvCache, KvCacheDtype};
pub use llama::LlamaModel;
