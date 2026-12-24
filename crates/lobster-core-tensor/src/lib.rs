//! Tipos, shapes, views, operações e representação do grafo tensorial.
//!
//! Este crate não conhece backends concretos (CPU, WGPU), modelos de linguagem,
//! GGUF ou templates de conversa. Neste estágio ele oferece o tensor contíguo
//! F32/F16, o tensor quantizado (Q8_0, Q4_0, Q4_K e Q6_K), a forma com
//! validação de overflow e a conversão binary16 (re-exportada de
//! `lobster-core-quant`).
//!
//! O grafo de operações será adicionado quando houver mais de uma operação
//! composta para justificar sua representação; por enquanto os modelos montam
//! as operações diretamente sobre o contrato de backend.

mod dtype;
mod error;
mod quant;
mod quantized;
mod shape;
mod storage;
mod tensor;

pub use dtype::DType;
pub use error::TensorError;
pub use lobster_core_quant::F16;
pub use shape::Shape;
pub use storage::SharedBytes;
pub use tensor::Tensor;
