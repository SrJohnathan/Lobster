//! Tokenizer para modelos GGUF a partir dos metadados do arquivo.
//!
//! Implementa dois modelos de tokenizer, reproduzindo o comportamento do
//! llama.cpp:
//! - SentencePiece (`tokenizer.ggml.model = "llama"`): normalização de espaços
//!   com `▁` (U+2581), prefixo de espaço, mesclagem gulosa por score e byte
//!   fallback;
//! - BPE estilo GPT-2 (`tokenizer.ggml.model = "gpt2"`): merges por rank,
//!   pré-tokenizadores `gpt-2`, `llama3` e `qwen2` e codificação de bytes.
//!
//! Modelos e pré-tokenizadores BPE ainda não implementados são rejeitados com
//! [`TokenizerError::UnsupportedModel`] e
//! [`TokenizerError::UnsupportedPreTokenizer`].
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

mod bpe;
mod bytes;
mod config;
mod decode;
mod encode;
mod error;
mod pretok;
mod special;
mod spm;
mod token_type;
mod tokenizer;
mod vocab;

pub use error::TokenizerError;
pub use token_type::TokenType;
pub use tokenizer::Tokenizer;
