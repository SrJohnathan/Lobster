//! Runtime de inferência: carrega o modelo, seleciona backend e mantém sessões.
//!
//! Este crate consome o leitor GGUF, a camada de modelos e um backend concreto
//! por meio dos contratos do Core. Ele oferece carregamento de modelos Llama
//! com backend CPU (padrão) ou GPU explícita (Vulkan ou WGPU), sessões com KV
//! cache próprio, geração greedy e geração com amostragem (temperatura, top-k,
//! top-p, min-p, penalidade de repetição), streaming por callback, cancelamento
//! e templates de conversa. O servidor entra na etapa seguinte.

mod backend;
mod chat;
mod chat_jinja;
mod chat_qwen4;
mod error;
mod model_dispatch;
mod rng;
mod runtime;
mod sampling;
mod stop;
mod timings;
mod vision;

pub use backend::BackendKind;
pub use chat::{
    ChatMessage, ChatRenderOptions, ChatTemplate, ReasoningEffort, Role, ToolCall, ToolDefinition,
};
pub use chat_jinja::render_jinja;
pub use error::RuntimeError;
pub use lobster_llm_models::KvCacheDtype;
pub use lobster_llm_vision::{Gemma4Vision, LlavaVision};
pub use runtime::{Runtime, Session, SessionPrefix};
pub use sampling::{GenerationConfig, SampledToken, Sampler, SamplingParams};
pub use stop::StopSequences;
pub use timings::{GenerationTimer, GenerationTimings};
pub use vision::{VISION_MARKER, VisionBackend, VisionImage, VisionProjector, VisionPrompt};
