//! Erros de entrada, carregamento e execução da visão.

use std::fmt;

use lobster_core_backend::BackendError;
use lobster_core_tensor::TensorError;
use lobster_llm_gguf::GgufError;

/// Falha ao preparar uma imagem ou executar o encoder CLIP.
#[derive(Debug)]
pub enum VisionError {
    /// Metadados, pesos ou dimensões incompatíveis.
    Invalid(String),
    /// Falha ao ler GGUF.
    Gguf(GgufError),
    /// Falha ao criar um tensor.
    Tensor(TensorError),
    /// Falha de execução do backend.
    Backend(BackendError),
    /// Falha ao decodificar uma imagem.
    Image(image::ImageError),
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => write!(f, "visão: {message}"),
            Self::Gguf(err) => write!(f, "GGUF de visão: {err}"),
            Self::Tensor(err) => write!(f, "tensor de visão: {err}"),
            Self::Backend(err) => write!(f, "backend de visão: {err}"),
            Self::Image(err) => write!(f, "imagem: {err}"),
        }
    }
}

impl std::error::Error for VisionError {}

impl From<GgufError> for VisionError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}
impl From<TensorError> for VisionError {
    fn from(err: TensorError) -> Self {
        Self::Tensor(err)
    }
}
impl From<BackendError> for VisionError {
    fn from(err: BackendError) -> Self {
        Self::Backend(err)
    }
}
impl From<image::ImageError> for VisionError {
    fn from(err: image::ImageError) -> Self {
        Self::Image(err)
    }
}
