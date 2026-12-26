//! Leitura de arquivos GGUF: cabeçalho, metadados, índices e acesso aos tensores via mmap.
//!
//! Pertence à camada LLM/formato de modelo, não ao Lobster Core. Todo arquivo é
//! tratado como dado não confiável: contagens, comprimentos, offsets e
//! dimensões são validados antes de qualquer alocação ou acesso.
//!
//! A API principal é [`GgufFile`], que mantém o arquivo mapeado em memória e
//! expõe metadados, informações dos tensores e fatias dos dados dos tensores.

mod error;
mod file;
mod ggml_type;
mod metadata;
mod parser;
mod reader;
mod split;
mod tensor;
mod types;
mod values;

pub use error::GgufError;
pub use file::{GgufFile, SharedSource};
pub use ggml_type::GgmlType;
pub use metadata::{ArrayValue, Metadata, MetadataValue};
pub use split::GgufSet;
pub use tensor::TensorInfo;
pub use types::GgufType;
