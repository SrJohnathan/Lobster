//! Camada MoE genérica: roteador softmax, top-k e especialista compartilhado.
//!
//! Segue o `build_moe_ffn` do llama.cpp para `qwen4exp`: o roteador F32 produz
//! logits por especialista, o softmax gera probabilidades, os `n_expert_used`
//! maiores são escolhidos (empate pelo menor índice), os pesos são divididos
//! pela soma dos escolhidos (clampada em `6.1035156e-5`, o menor normal F16)
//! e multiplicados por `weight_scale` quando diferente de 0 e 1. Cada
//! especialista é um tensor quantizado 3D `[n_expert, linhas, colunas]`;
//! apenas os tensores dos especialistas escolhidos são entregues ao backend,
//! sem cópia dos bytes do mmap. O especialista compartilhado é uma FFN SiLU
//! densa com gate sigmoide `sigmoid(x · ffn_gate_inp_shexp)`.

mod batch;
mod batch_scratch;
mod experts;
mod layer;
mod routing;
mod scratch;

pub use batch_scratch::MoeBatchScratch;
pub use experts::{ExpertStack, SharedExpert};
pub use layer::MoeLayer;
pub use scratch::MoeScratch;

#[cfg(test)]
pub(crate) use routing::{MIN_WEIGHT_SUM, finalize_weights, select_top_k, softmax_into};

#[cfg(test)]
mod tests;
