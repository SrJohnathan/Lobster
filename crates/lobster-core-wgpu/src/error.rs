//! Erros de inicialização do backend WGPU.

use std::fmt;

use lobster_core_backend::BackendError;

/// Erro retornado ao criar ou inicializar o backend WGPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WgpuError {
    /// Nenhum adaptador WGPU compatível foi encontrado no ambiente.
    Unavailable(String),
    /// Falha ao solicitar ou criar o dispositivo WGPU.
    Device(String),
    /// Falha ao compilar um shader WGSL ou criar um pipeline de computação.
    Shader(String),
}

impl fmt::Display for WgpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(detail) => write!(f, "WGPU indisponível: {detail}"),
            Self::Device(detail) => write!(f, "falha no dispositivo WGPU: {detail}"),
            Self::Shader(detail) => write!(f, "falha no shader WGPU: {detail}"),
        }
    }
}

impl std::error::Error for WgpuError {}

impl From<WgpuError> for BackendError {
    fn from(err: WgpuError) -> Self {
        Self::ExecutionFailed {
            op: "wgpu",
            detail: err.to_string(),
        }
    }
}
