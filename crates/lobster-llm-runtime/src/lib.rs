//! Runtime de inferência: carrega o modelo, seleciona backend e mantém sessões.
//!
//! Este crate consome o leitor GGUF, a camada de modelos e um backend concreto
//! por meio dos contratos do Core. Neste estágio ele oferece carregamento de
//! modelos Llama F32/F16 com backend CPU, sessões com KV cache próprio e
//! geração greedy simples. Sampling avançado, templates e streaming entram nas
//! fases seguintes.

mod error;
mod runtime;

pub use error::RuntimeError;
pub use runtime::{Runtime, Session};
