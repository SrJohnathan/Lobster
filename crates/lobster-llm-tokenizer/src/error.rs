//! Erros de carregamento e uso do tokenizer.

use std::fmt;

/// Erros retornados ao carregar ou usar o tokenizer.
#[derive(Debug)]
pub enum TokenizerError {
    /// Metadado obrigatório ausente no arquivo GGUF.
    MissingMetadata(&'static str),
    /// Metadado presente, mas com tipo diferente do esperado.
    InvalidMetadataType {
        /// Chave do metadado.
        key: &'static str,
        /// Tipo esperado.
        expected: &'static str,
    },
    /// Modelo de tokenizer presente no GGUF ainda não suportado.
    UnsupportedModel(String),
    /// Pré-tokenizador BPE (`tokenizer.ggml.pre`) ainda não suportado.
    UnsupportedPreTokenizer(String),
    /// Lista de tokens vazia.
    EmptyVocab,
    /// Vocabulário grande demais para ser indexado em `u32`.
    VocabTooLarge(usize),
    /// Array de scores menor que a lista de tokens.
    ScoresTooShort {
        /// Quantidade de scores encontrada.
        scores: usize,
        /// Quantidade de tokens.
        tokens: usize,
    },
    /// Array de tipos de token menor que a lista de tokens.
    TokenTypesTooShort {
        /// Quantidade de tipos encontrada.
        types: usize,
        /// Quantidade de tokens.
        tokens: usize,
    },
    /// Identificador de token especial fora do vocabulário ou negativo.
    InvalidSpecialTokenId {
        /// Chave do metadado.
        key: &'static str,
        /// Identificador encontrado.
        id: i64,
        /// Tamanho do vocabulário.
        vocab_size: usize,
    },
    /// Valor desconhecido em `tokenizer.ggml.metaspace.prepend_scheme`.
    InvalidPrependScheme(String),
    /// `add_bos_token` ativo, mas o token BOS não está definido.
    MissingBosToken,
    /// `add_eos_token` ativo, mas o token EOS não está definido.
    MissingEosToken,
    /// Não há token de byte (`<0xXX>`) para o byte informado.
    MissingByteToken(u8),
    /// Identificador de token fora do vocabulário.
    UnknownToken(u32),
    /// Token do tipo BYTE com texto fora do formato `<0xXX>`.
    InvalidByteToken(u32),
    /// Os bytes decodificados não formam UTF-8 válido.
    InvalidUtf8,
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingMetadata(key) => write!(f, "metadado obrigatório ausente: {key}"),
            Self::InvalidMetadataType { key, expected } => {
                write!(f, "metadado '{key}' deveria ser {expected}")
            }
            Self::UnsupportedModel(model) => {
                write!(f, "modelo de tokenizer não suportado: {model}")
            }
            Self::UnsupportedPreTokenizer(name) => {
                write!(f, "pré-tokenizador BPE não suportado: {name}")
            }
            Self::EmptyVocab => write!(f, "vocabulário de tokens vazio"),
            Self::VocabTooLarge(len) => {
                write!(f, "vocabulário grande demais para u32: {len} tokens")
            }
            Self::ScoresTooShort { scores, tokens } => write!(
                f,
                "array de scores menor que o vocabulário ({scores} < {tokens})"
            ),
            Self::TokenTypesTooShort { types, tokens } => write!(
                f,
                "array de token_type menor que o vocabulário ({types} < {tokens})"
            ),
            Self::InvalidSpecialTokenId {
                key,
                id,
                vocab_size,
            } => write!(
                f,
                "id inválido em {key}: {id} (vocabulário tem {vocab_size} tokens)"
            ),
            Self::InvalidPrependScheme(scheme) => {
                write!(f, "esquema de prefixo de espaço desconhecido: {scheme}")
            }
            Self::MissingBosToken => write!(f, "token BOS não definido no vocabulário"),
            Self::MissingEosToken => write!(f, "token EOS não definido no vocabulário"),
            Self::MissingByteToken(byte) => {
                write!(f, "token de byte ausente para 0x{byte:02X}")
            }
            Self::UnknownToken(id) => write!(f, "token fora do vocabulário: {id}"),
            Self::InvalidByteToken(id) => {
                write!(f, "token {id} do tipo BYTE não segue o formato <0xXX>")
            }
            Self::InvalidUtf8 => write!(f, "os bytes decodificados não são UTF-8 válido"),
        }
    }
}

impl std::error::Error for TokenizerError {}
