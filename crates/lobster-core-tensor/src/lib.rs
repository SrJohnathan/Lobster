//! Tipos, shapes, views, operações e representação do grafo tensorial.
//!
//! Este crate não conhece backends concretos (CPU, WGPU), modelos de linguagem,
//! GGUF ou templates de conversa. Neste estágio ele oferece o tensor contíguo
//! F32/F16, a forma com validação de overflow e a conversão binary16.
//!
//! O grafo de operações será adicionado quando houver mais de uma operação
//! composta para justificar sua representação; por enquanto os modelos montam
//! as operações diretamente sobre o contrato de backend.

mod dtype;
mod error;
mod f16;
mod shape;
mod tensor;

pub use dtype::DType;
pub use error::TensorError;
pub use f16::F16;
pub use shape::Shape;
pub use tensor::Tensor;
