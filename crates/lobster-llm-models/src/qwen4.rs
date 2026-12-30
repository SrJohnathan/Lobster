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
mod device_forward;
mod forward;
mod hc;
mod math;
mod model;
pub(crate) mod mtp;
mod mtp_batch;
mod mtp_cache;
mod mtp_forward;
mod mtp_workspace;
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

pub use cache::{Qwen4Cache, Qwen4RecurrentSnapshot};
pub use config::{PleConfig, Qwen4Config, Qwen4SsmConfig};
pub use delta_net::DeltaNetLayer;
pub use forward::Qwen4ForwardOutput;
pub use model::Qwen4Model;
pub use mtp_cache::Qwen4MtpCache;
pub use mtp_forward::Qwen4MtpOutput;
pub use mtp_workspace::Qwen4MtpWorkspace;
pub use ple::PleLayer;
pub use qsa::QsaLayer;
pub use workspace::Qwen4Workspace;
