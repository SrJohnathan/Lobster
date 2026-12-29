//! Seleção explícita do backend concreto usado pelo runtime.
//!
//! O runtime é o único ponto da camada LLM que instancia backends concretos;
//! CPU continua sendo o padrão e os backends GPU são opcionais em tempo de
//! execução, selecionados pelo nome (`cpu`, `vulkan` ou `wgpu`).

use std::fmt;
use std::str::FromStr;

use lobster_core_backend::{Backend, BackendError};
use lobster_core_cpu::CpuBackend;
use lobster_core_vulkan::VulkanBackend;
use lobster_core_wgpu::WgpuBackend;

/// Backend concreto escolhido para executar uma [`Runtime`](crate::Runtime).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendKind {
    /// Backend CPU escalar/SIMD com pool de threads.
    #[default]
    Cpu,
    /// Backend GPU sobre Vulkan 1.0.
    Vulkan,
    /// Backend GPU sobre WGPU (Vulkan ou DX12, conforme o adaptador).
    Wgpu,
}

impl BackendKind {
    /// Nome canônico usado em opções de linha de comando e mensagens.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
            Self::Wgpu => "wgpu",
        }
    }

    /// Indica se a quantidade de threads fornecida ao runtime se aplica a este
    /// backend; apenas o backend CPU usa threads configuráveis.
    #[must_use]
    pub fn uses_threads(self) -> bool {
        matches!(self, Self::Cpu)
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BackendKind {
    type Err = String;

    /// Aceita `cpu`, `vulkan` ou `wgpu` sem diferenciar maiúsculas/minúsculas.
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "vulkan" => Ok(Self::Vulkan),
            "wgpu" => Ok(Self::Wgpu),
            _ => Err(format!(
                "backend desconhecido: {raw} (use cpu, vulkan ou wgpu)"
            )),
        }
    }
}

/// Instancia o backend concreto escolhido.
///
/// `threads` só é usado por [`BackendKind::Cpu`]; para os backends GPU é
/// ignorado. `vulkan_cache_bytes`, quando presente, fixa o orçamento do cache
/// de pesos Vulkan; `None` usa o orçamento automático (ou o ambiente). Falhas
/// de inicialização de GPU (adaptador indisponível, dispositivo ou shader)
/// retornam [`BackendError::ExecutionFailed`].
pub(crate) fn create_backend(
    kind: BackendKind,
    threads: usize,
    vulkan_cache_bytes: Option<u64>,
) -> Result<Box<dyn Backend>, BackendError> {
    match kind {
        BackendKind::Cpu => Ok(Box::new(CpuBackend::with_threads(threads)?)),
        BackendKind::Vulkan => {
            let backend = match vulkan_cache_bytes {
                Some(bytes) => VulkanBackend::new_with_weight_budget(bytes),
                None => VulkanBackend::new(),
            };
            Ok(Box::new(backend.map_err(BackendError::from)?))
        }
        BackendKind::Wgpu => Ok(Box::new(WgpuBackend::new().map_err(BackendError::from)?)),
    }
}
