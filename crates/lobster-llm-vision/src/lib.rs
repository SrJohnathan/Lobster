//! Encoder CLIP e projetor MLP para imagens do LLaVA 1.5.

mod config;
mod encoder;
mod error;
mod gemma4;
mod image_input;
mod weights;

pub use encoder::LlavaVision;
pub use error::VisionError;
pub use gemma4::Gemma4Vision;
