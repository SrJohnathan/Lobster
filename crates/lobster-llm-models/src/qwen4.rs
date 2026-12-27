//! Arquitetura Qwen4 (`qwen4exp`): configuração, hyper-connections e esqueleto.
//!
//! Fase B1 do plano `docs/qwen4-moe.md`: lê e valida os metadados, carrega os
//! tensores de embedding/saída e das hyper-connections dos dois shards e
//! executa um bloco denso sintético (HC mix → bloco identidade → HC combine).
//! Atenção QSA, delta net, PLE e MoE entram nas fases seguintes.

mod cache;
mod config;
mod delta_cache;
mod delta_net;
mod hc;
mod math;
mod model;
mod ple;
mod ple_cache;
mod qsa;
mod qsa_cache;
mod weights;

#[cfg(test)]
mod tests;

pub use cache::Qwen4Cache;
pub use config::{PleConfig, Qwen4Config, Qwen4SsmConfig};
pub use delta_net::DeltaNetLayer;
pub use model::Qwen4Model;
pub use ple::PleLayer;
pub use qsa::QsaLayer;
