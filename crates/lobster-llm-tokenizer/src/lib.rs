//! Tokenizer para modelos GGUF a partir dos metadados do arquivo.
//!
//! Implementa inicialmente o tokenizer SentencePiece (`tokenizer.ggml.model = "llama"`),
//! reproduzindo o algoritmo do llama.cpp: normalização de espaços com `▁`
//! (U+2581), prefixo de espaço, mesclagem gulosa por score e byte fallback.
//!
//! O tokenizer BPE estilo GPT-2 ainda não está implementado e é rejeitado com
//! [`TokenizerError::UnsupportedModel`].
//!
//! # Exemplo
//!
//! ```no_run
//! use lobster_llm_gguf::GgufFile;
//! use lobster_llm_tokenizer::Tokenizer;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let gguf = GgufFile::open("modelo.gguf")?;
//! let tokenizer = Tokenizer::from_gguf(&gguf)?;
//! let ids = tokenizer.encode("Olá, mundo!", true)?;
//! let texto = tokenizer.decode(&ids)?;
//! # let _ = (ids, texto);
//! # Ok(())
//! # }
//! ```

mod config;
mod error;
mod special;
mod spm;
mod token_type;
mod tokenizer;
mod vocab;

pub use error::TokenizerError;
pub use token_type::TokenType;
pub use tokenizer::Tokenizer;
