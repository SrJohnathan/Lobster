//! Leitura dos metadados de configuração do tokenizer no GGUF.
//!
//! Os valores ausentes usam os padrões do llama.cpp; valores presentes com
//! tipo inesperado ou fora do vocabulário viram erro de carregamento.

use lobster_llm_gguf::{Metadata, MetadataValue};

use crate::error::TokenizerError;
use crate::pretok::PreTokenizer;

/// Configuração derivada de `tokenizer.ggml.pre` para tokenizers BPE.
pub(crate) struct BpePreConfig {
    pub(crate) pre: PreTokenizer,
    pub(crate) ignore_merges: bool,
    pub(crate) add_bos_default: bool,
}

/// Resolve o nome de `tokenizer.ggml.pre` para o pré-tokenizador e os padrões associados.
///
/// Os nomes e padrões acompanham `llama_vocab::load` e `llama_vocab_get_bpe_pre`
/// do llama.cpp. Nomes não implementados retornam
/// [`TokenizerError::UnsupportedPreTokenizer`].
pub(crate) fn parse_pre(name: &str) -> Result<BpePreConfig, TokenizerError> {
    let (pre, ignore_merges, add_bos_default) = match name {
        "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es" | "jina-v2-de"
        | "a.x-4.0" | "mellum" | "modern-bert" | "mpt" | "olmo" | "jais" | "trillion"
        | "granite-docling" | "exaone4" => (PreTokenizer::Gpt2, false, false),
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0"
        | "jina-v5-nano" | "lfm2" => (PreTokenizer::Llama3, true, true),
        "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "domyn-edge" | "stablelm2"
        | "hunyuan" | "solar-open" | "grok-2" => (PreTokenizer::Qwen2, false, false),
        "qwen35" => (PreTokenizer::Qwen35, false, false),
        // Qwen4 usa o mesmo pré-tokenizador do qwen35, mas ignora as mesclagens
        // do BPE (como no llama.cpp): cada pedaço vira um único token.
        "qwen4" => (PreTokenizer::Qwen35, true, false),
        other => {
            return Err(TokenizerError::UnsupportedPreTokenizer(other.to_owned()));
        }
    };
    Ok(BpePreConfig {
        pre,
        ignore_merges,
        add_bos_default,
    })
}

/// Esquema de prefixo de espaço declarado em `tokenizer.ggml.metaspace.prepend_scheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrependScheme {
    /// Prefixo aplicado em cada fragmento de texto (comportamento padrão do SPM).
    Never,
    /// Prefixo aplicado apenas no início da entrada.
    First,
    /// Equivalente a `Never` para o fluxo SPM atual.
    Always,
}

/// Lê um id de token especial dos metadados, validando contra o vocabulário.
pub(crate) fn token_id(
    metadata: &Metadata,
    key: &'static str,
    default: Option<u32>,
    vocab_len: usize,
) -> Result<Option<u32>, TokenizerError> {
    let raw: i64 = match metadata.get(key) {
        None => {
            return match default {
                None => Ok(None),
                Some(id) => validate_id(key, i64::from(id), vocab_len).map(Some),
            };
        }
        Some(MetadataValue::U32(value)) => i64::from(*value),
        Some(MetadataValue::I32(value)) => i64::from(*value),
        Some(_) => {
            return Err(TokenizerError::InvalidMetadataType {
                key,
                expected: "uint32",
            });
        }
    };
    validate_id(key, raw, vocab_len).map(Some)
}

/// Valida que um id está dentro do vocabulário.
fn validate_id(key: &'static str, id: i64, vocab_len: usize) -> Result<u32, TokenizerError> {
    match u32::try_from(id) {
        Ok(value) if (value as usize) < vocab_len => Ok(value),
        _ => Err(TokenizerError::InvalidSpecialTokenId {
            key,
            id,
            vocab_size: vocab_len,
        }),
    }
}

/// Lê um metadado booleano opcional com valor padrão.
pub(crate) fn flag(
    metadata: &Metadata,
    key: &'static str,
    default: bool,
) -> Result<bool, TokenizerError> {
    match metadata.get(key) {
        None => Ok(default),
        Some(MetadataValue::Bool(value)) => Ok(*value),
        Some(_) => Err(TokenizerError::InvalidMetadataType {
            key,
            expected: "bool",
        }),
    }
}

/// Lê o esquema de prefixo de espaço (`never`, `first` ou `always`).
pub(crate) fn parse_prepend_scheme(metadata: &Metadata) -> Result<PrependScheme, TokenizerError> {
    const KEY: &str = "tokenizer.ggml.metaspace.prepend_scheme";
    match metadata.get(KEY) {
        None => Ok(PrependScheme::Never),
        Some(MetadataValue::String(scheme)) => match scheme.as_str() {
            "never" => Ok(PrependScheme::Never),
            "first" => Ok(PrependScheme::First),
            "always" => Ok(PrependScheme::Always),
            other => Err(TokenizerError::InvalidPrependScheme(other.to_owned())),
        },
        Some(_) => Err(TokenizerError::InvalidMetadataType {
            key: KEY,
            expected: "string",
        }),
    }
}
