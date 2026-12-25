//! Erros de inicialização do backend Vulkan.

use std::fmt;

use lobster_core_backend::BackendError;

/// Erro retornado ao criar ou inicializar o backend Vulkan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VulkanError {
    /// O loader Vulkan não pôde ser carregado ou não há dispositivo utilizável.
    Unavailable(String),
    /// Falha ao criar objetos Vulkan (instância, dispositivo, memória ou fila).
    Device(String),
    /// Falha ao criar um pipeline de computa��ǜo a partir do SPIR-V gerado.
    Shader(String),
}

impl fmt::Display for VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(detail) => write!(f, "Vulkan indisponível: {detail}"),
            Self::Device(detail) => write!(f, "falha no dispositivo Vulkan: {detail}"),
            Self::Shader(detail) => write!(f, "falha no shader Vulkan: {detail}"),
        }
    }
}

impl std::error::Error for VulkanError {}

impl From<VulkanError> for BackendError {
    fn from(err: VulkanError) -> Self {
        Self::ExecutionFailed {
            op: "vulkan",
            detail: err.to_string(),
        }
    }
}
