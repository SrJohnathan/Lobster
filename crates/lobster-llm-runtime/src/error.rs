//! Erros do runtime de inferência.

use std::fmt;

use lobster_core_backend::BackendError;
use lobster_core_tensor::TensorError;
use lobster_llm_gguf::GgufError;
use lobster_llm_models::ModelError;
use lobster_llm_vision::VisionError;

/// Erros retornados pelo runtime.
#[derive(Debug)]
pub enum RuntimeError {
    /// Erro no encoder visual.
    Vision(VisionError),
    /// Erro ao abrir ou ler o arquivo GGUF.
    Gguf(GgufError),
    /// Erro de modelo (configuração, pesos, KV cache ou execução).
    Model(ModelError),
    /// Erro de backend ao configurar ou executar o backend.
    Backend(BackendError),
    /// Erro de tensor ao alocar buffers do runtime.
    Tensor(TensorError),
    /// Parâmetro de amostragem inválido ou logits sem valores utilizáveis.
    InvalidSampling(&'static str),
    /// O GGUF não tem template de conversa ou o template não é reconhecido.
    UnsupportedChatTemplate,
    /// Mensagens ou papéis inválidos para o template de conversa.
    InvalidChat(&'static str),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vision(err) => write!(f, "{err}"),
            Self::Gguf(err) => write!(f, "erro GGUF: {err}"),
            Self::Model(err) => write!(f, "{err}"),
            Self::Backend(err) => write!(f, "erro de backend: {err}"),
            Self::Tensor(err) => write!(f, "erro de tensor: {err}"),
            Self::InvalidSampling(message) => write!(f, "amostragem inválida: {message}"),
            Self::UnsupportedChatTemplate => {
                write!(f, "template de conversa ausente ou não suportado")
            }
            Self::InvalidChat(message) => write!(f, "conversa inválida: {message}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

impl From<VisionError> for RuntimeError {
    fn from(err: VisionError) -> Self {
        Self::Vision(err)
    }
}

impl From<GgufError> for RuntimeError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<ModelError> for RuntimeError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl From<BackendError> for RuntimeError {
    fn from(err: BackendError) -> Self {
        Self::Backend(err)
    }
}

impl From<TensorError> for RuntimeError {
    fn from(err: TensorError) -> Self {
        Self::Tensor(err)
    }
}
