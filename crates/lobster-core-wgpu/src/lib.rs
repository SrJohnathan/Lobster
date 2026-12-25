//! Backend de computação sobre WGPU (Vulkan/DX12) para o Lobster Core.
//!
//! O backend expõe [`WgpuBackend`], que implementa o contrato neutro
//! [`lobster_core_backend::Backend`]. A implementação inicial usa Vulkan ou
//! DX12 conforme o adaptador disponível: os shaders WGSL embutidos são
//! compilados pelo próprio WGPU e cada operação faz upload dos operandos,
//! executa um pipeline de computação síncrono e lê as saídas via buffer de
//! readback. Pesos quantizados (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`) são enviados
//! crus e decodificados no shader, bloco a bloco. Pesos somente leitura são
//! mantidos em um cache LRU no dispositivo (orçamento padrão de 1 GiB,
//! configurável por [`WgpuBackend::new_with_weight_budget`]), indexado pelo
//! identificador de conteúdo do tensor, para não serem reenviados a cada
//! operação.

mod backend;
mod cache;
mod context;
mod device;
mod error;
mod exec;
mod future;
mod host;
mod memory;
mod metrics;
mod ops_attention;
mod ops_elementwise;
mod ops_embedding;
mod ops_product;
mod ops_rope;
mod plan;
mod preload;
mod shader;
mod validate;

pub use device::WgpuBackend;
pub use error::WgpuError;
pub use metrics::{WgpuDeviceInfo, WgpuMetrics};
