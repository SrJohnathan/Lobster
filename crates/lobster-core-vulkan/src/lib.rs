//! Backend Vulkan de computação para o Lobster Core.
//!
//! Este crate é independente dos demais backends e da camada LLM. Ele expõe
//! [`VulkanBackend`], que implementa o contrato neutro
//! [`lobster_core_backend::Backend`] usando Vulkan 1.0 via `ash` e shaders
//! WGSL traduzidos para SPIR-V 1.0 em tempo de build com `naga` (Rust puro,
//! sem compilador externo); em execução o backend só cria os pipelines a partir
//! desse SPIR-V embutido.
//!
//! Nesta fase, cada operação copia os operandos do host para buffers de
//! dispositivo (`DEVICE_LOCAL`, com fallback host-visível) via staging,
//! executa um pipeline de computação síncrono e lê a saída por outro staging.
//! Pesos quantizados (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`) são enviados crus e
//! decodificados no shader, bloco a bloco, sem expansão para F32. Pesos
//! somente leitura ficam em um cache LRU no dispositivo (orçamento padrão de
//! 1 GiB, configurável por [`VulkanBackend::new_with_weight_budget`]),
//! indexado pelo identificador de conteúdo do tensor, para não serem
//! reenviados a cada operação.

mod backend;
mod cache;
mod command;
mod context;
mod device;
mod error;
mod exec;
mod host;
mod init;
mod memory;
mod metrics;
mod ops_attention;
mod ops_elementwise;
mod ops_embedding;
mod ops_product;
mod ops_rope;
mod pipeline;
mod plan;
mod preload;
mod preload_chunk;
mod profile;
mod q8_0_layout;
mod shader;
mod slab;
mod transfer;
mod upload;
mod upload_batch;
mod validate;

pub use device::VulkanBackend;
pub use error::VulkanError;
pub use metrics::{VulkanDeviceInfo, VulkanMetrics};
