//! Arquitetura Qwen4 (`qwen4exp`): configuração, tronco completo e forward.
//!
//! Fase B5 do plano `docs/qwen4-moe.md`: além dos metadados, carrega o tronco
//! inteiro dos shards (hyper-connections, QSA ou delta net por camada, PLE e
//! MoE) e executa o forward por token sobre o cache híbrido.

mod blocks;
mod cache;
mod config;
mod delta_cache;
mod delta_net;
mod forward;
mod hc;
mod math;
mod model;
pub(crate) mod mtp;
mod ple;
mod ple_cache;
mod prefill;
pub(crate) mod profile;
mod qsa;
mod qsa_cache;
mod simd;
mod weights;
mod workspace;

#[cfg(test)]
mod tests;

pub use cache::Qwen4Cache;
pub use config::{PleConfig, Qwen4Config, Qwen4SsmConfig};
pub use delta_net::DeltaNetLayer;
pub use model::Qwen4Model;
pub use ple::PleLayer;
pub use qsa::QsaLayer;
pub use workspace::Qwen4Workspace;
