//! Arquiteturas de modelos e construção das operações (Llama primeiro, Qwen depois).
//!
//! O crate carrega configuração e pesos do GGUF para tensores do Core e monta o
//! forward chamando apenas o contrato [`Backend`](lobster_core_backend::Backend);
//! não escolhe nem instancia backends concretos. Neste estágio, apenas a
//! arquitetura Llama com pesos F32/F16 está implementada.

mod config;
mod error;
mod kv_cache;
mod llama;
mod weights;
mod workspace;

pub use config::LlamaConfig;
pub use error::ModelError;
pub use kv_cache::KvCache;
pub use llama::LlamaModel;
