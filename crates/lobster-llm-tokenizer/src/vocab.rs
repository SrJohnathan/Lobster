//! Vocabulário carregado dos metadados GGUF.

use std::collections::HashMap;

use lobster_llm_gguf::{ArrayValue, GgufFile, Metadata};

use crate::error::TokenizerError;
use crate::token_type::TokenType;

/// Chave do array de textos dos tokens.
const TOKENS_KEY: &str = "tokenizer.ggml.tokens";
/// Chave do array de scores (log-probabilidades) dos tokens.
const SCORES_KEY: &str = "tokenizer.ggml.scores";
/// Chave do array de tipos de token.
const TOKEN_TYPE_KEY: &str = "tokenizer.ggml.token_type";

/// Dados de um token do vocabulário.
pub(crate) struct TokenData {
    pub(crate) text: String,
    pub(crate) score: f32,
    pub(crate) token_type: TokenType,
}

/// Vocabulário imutável com índices de texto para id e de bytes para tokens `<0xXX>`.
pub(crate) struct Vocab {
    tokens: Vec<TokenData>,
    token_to_id: HashMap<String, u32>,
    byte_tokens: [Option<u32>; 256],
}

impl Vocab {
    /// Carrega tokens, scores e tipos a partir dos metadados do GGUF.
    ///
    /// O array de tokens é obrigatório; scores e tipos são opcionais (score 0
    /// e tipo `Normal` quando ausentes), mas precisam cobrir todos os tokens se
    /// presentes, como no llama.cpp.
    pub(crate) fn from_gguf(gguf: &GgufFile) -> Result<Self, TokenizerError> {
        let metadata = gguf.metadata();
        let raw_tokens = string_array(metadata, TOKENS_KEY)?;
        if raw_tokens.is_empty() {
            return Err(TokenizerError::EmptyVocab);
        }
        if raw_tokens.len() > u32::MAX as usize {
            return Err(TokenizerError::VocabTooLarge(raw_tokens.len()));
        }

        let scores = load_scores(metadata, raw_tokens.len())?;
        let token_types = load_token_types(metadata, raw_tokens.len())?;

        let mut tokens = Vec::with_capacity(raw_tokens.len());
        let mut token_to_id = HashMap::with_capacity(raw_tokens.len());
        for (index, raw) in raw_tokens.iter().enumerate() {
            let id = index as u32;
            // Tokens vazios recebem um nome sintético, como no llama.cpp.
            let text = if raw.is_empty() {
                format!("[EMPTY_{index}]")
            } else {
                raw.clone()
            };
            token_to_id.insert(text.clone(), id);
            tokens.push(TokenData {
                text,
                score: scores[index],
                token_type: token_types[index],
            });
        }

        let mut vocab = Self {
            tokens,
            token_to_id,
            byte_tokens: [None; 256],
        };
        vocab.byte_tokens = vocab.resolve_byte_tokens();
        Ok(vocab)
    }

    /// Busca o id de um texto exato no vocabulário.
    pub(crate) fn token_to_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text).copied()
    }

    /// Retorna os dados de um token pelo id.
    pub(crate) fn token(&self, id: u32) -> Option<&TokenData> {
        usize::try_from(id)
            .ok()
            .and_then(|index| self.tokens.get(index))
    }

    /// Retorna o token que representa um byte individual, se existir.
    pub(crate) fn byte_token(&self, byte: u8) -> Option<u32> {
        self.byte_tokens[usize::from(byte)]
    }

    /// Quantidade de tokens do vocabulário.
    pub(crate) fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Itera sobre todos os tokens na ordem do vocabulário.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, &TokenData)> {
        self.tokens
            .iter()
            .enumerate()
            .map(|(index, data)| (index as u32, data))
    }

    /// Pré-calcula o mapa de byte para token de byte (`<0xXX>`, ou o caractere
    /// ASCII como fallback, como no llama.cpp).
    fn resolve_byte_tokens(&self) -> [Option<u32>; 256] {
        let mut byte_tokens = [None; 256];
        for byte in 0..=255u8 {
            let hex_name = format!("<0x{byte:02X}>");
            let id = self.token_to_id.get(&hex_name).copied().or_else(|| {
                if byte.is_ascii() {
                    let single = (byte as char).to_string();
                    self.token_to_id.get(&single).copied()
                } else {
                    None
                }
            });
            byte_tokens[usize::from(byte)] = id;
        }
        byte_tokens
    }
}

/// Extrai um array de strings obrigatório dos metadados.
fn string_array<'a>(
    metadata: &'a Metadata,
    key: &'static str,
) -> Result<&'a [String], TokenizerError> {
    let value = metadata
        .get(key)
        .ok_or(TokenizerError::MissingMetadata(key))?;
    value
        .as_array()
        .and_then(ArrayValue::as_strings)
        .ok_or(TokenizerError::InvalidMetadataType {
            key,
            expected: "array de strings",
        })
}

/// Carrega os scores (`float32` ou `int32`), usando zeros quando ausentes.
fn load_scores(metadata: &Metadata, token_count: usize) -> Result<Vec<f32>, TokenizerError> {
    let Some(value) = metadata.get(SCORES_KEY) else {
        return Ok(vec![0.0; token_count]);
    };
    let scores = match value.as_array() {
        Some(ArrayValue::F32(values)) => values.clone(),
        Some(ArrayValue::I32(values)) => values.iter().map(|&value| value as f32).collect(),
        _ => {
            return Err(TokenizerError::InvalidMetadataType {
                key: SCORES_KEY,
                expected: "array de float32 ou int32",
            });
        }
    };
    if scores.len() < token_count {
        return Err(TokenizerError::ScoresTooShort {
            scores: scores.len(),
            tokens: token_count,
        });
    }
    Ok(scores)
}

/// Carrega os tipos de token, usando `Normal` quando o array estiver ausente.
fn load_token_types(
    metadata: &Metadata,
    token_count: usize,
) -> Result<Vec<TokenType>, TokenizerError> {
    let Some(value) = metadata.get(TOKEN_TYPE_KEY) else {
        return Ok(vec![TokenType::Normal; token_count]);
    };
    let types = value.as_array().and_then(ArrayValue::as_i32s).ok_or(
        TokenizerError::InvalidMetadataType {
            key: TOKEN_TYPE_KEY,
            expected: "array de int32",
        },
    )?;
    if types.len() < token_count {
        return Err(TokenizerError::TokenTypesTooShort {
            types: types.len(),
            tokens: token_count,
        });
    }
    Ok(types[..token_count]
        .iter()
        .map(|&value| TokenType::from_i32(value))
        .collect())
}
