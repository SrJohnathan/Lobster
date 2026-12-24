//! Runtime de inferência: carrega o modelo, seleciona backend e mantém sessões.
//!
//! Este crate consome o leitor GGUF, a camada de modelos e um backend concreto
//! por meio dos contratos do Core. Ele oferece carregamento de modelos Llama
//! com backend CPU, sessões com KV cache próprio, geração greedy e geração com
//! amostragem (temperatura, top-k, top-p, min-p, penalidade de repetição),
//! streaming por callback e cancelamento. Templates de conversa e o servidor
//! entram nas etapas seguintes.

mod error;
mod runtime;
mod sampling;

pub use error::RuntimeError;
pub use runtime::{Runtime, Session};
pub use sampling::{GenerationConfig, Sampler, SamplingParams};
