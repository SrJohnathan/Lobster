//! Decodificação de ids de token em bytes para SPM e BPE.

use crate::bytes;
use crate::error::TokenizerError;
use crate::token_type::TokenType;
use crate::tokenizer::{Tokenizer, TokenizerKind};
use crate::vocab::TokenData;

/// Símbolo usado pelo SentencePiece para representar espaços (U+2581).
const ESCAPED_SPACE: &str = "\u{2581}";

/// Decodifica ids em bytes brutos, sem exigir UTF-8 válido.
///
/// Reproduz `detokenize` do llama.cpp com `remove_special = true`: remove BOS
/// e EOS das pontas quando configurados, omite tokens de controle e
/// desconhecidos e remove o espaço inicial do primeiro pedaço quando o modelo
/// usa prefixo de espaço (apenas SPM).
pub(crate) fn decode_bytes(tokenizer: &Tokenizer, ids: &[u32]) -> Result<Vec<u8>, TokenizerError> {
    decode_bytes_with(tokenizer, ids, false)
}

/// Decodifica preservando o texto de tokens de controle e desconhecidos.
///
/// Usado no chat para manter marcadores como `response` e `[tool_call]` no
/// texto entregue ao parser de raciocínio e ferramentas.
pub(crate) fn decode_bytes_preserving_special(
    tokenizer: &Tokenizer,
    ids: &[u32],
) -> Result<Vec<u8>, TokenizerError> {
    decode_bytes_with(tokenizer, ids, true)
}

// Implementação comum; `preserve_special` mantém o texto dos tokens especiais
// em vez de omiti-los, como em `llama_detokenize` com `remove_special = false`.
fn decode_bytes_with(
    tokenizer: &Tokenizer,
    ids: &[u32],
    preserve_special: bool,
) -> Result<Vec<u8>, TokenizerError> {
    let mut ids = ids;
    let mut remove_space =
        matches!(&tokenizer.kind, TokenizerKind::Spm(config) if config.add_space_prefix);
    if tokenizer.add_bos && ids.first().copied() == tokenizer.bos_id {
        remove_space = false;
        ids = &ids[1..];
    }
    if tokenizer.add_eos && !ids.is_empty() && ids.last().copied() == tokenizer.eos_id {
        ids = &ids[..ids.len() - 1];
    }

    let mut bytes = Vec::new();
    for &id in ids {
        let data = tokenizer
            .vocab
            .token(id)
            .ok_or(TokenizerError::UnknownToken(id))?;
        let is_special = matches!(data.token_type, TokenType::Unknown | TokenType::Control);
        let mut piece = if is_special {
            if preserve_special {
                data.text.as_bytes().to_vec()
            } else {
                Vec::new()
            }
        } else {
            piece_bytes(&tokenizer.kind, id, data)?
        };
        if remove_space && piece.first() == Some(&b' ') {
            piece.remove(0);
        }
        remove_space = false;
        bytes.extend_from_slice(&piece);
    }
    Ok(bytes)
}

/// Produz os bytes de um pedaço de token conforme o tipo de tokenizer.
fn piece_bytes(kind: &TokenizerKind, id: u32, data: &TokenData) -> Result<Vec<u8>, TokenizerError> {
    match kind {
        TokenizerKind::Spm(_) => Ok(spm_piece_bytes(id, data)?),
        TokenizerKind::Bpe(bpe) if bpe.is_metaspace() => spm_piece_bytes(id, data),
        TokenizerKind::Bpe(_) => bpe_piece_bytes(id, data),
    }
}

/// Bytes de um token no vocabulário SentencePiece (`▁` vira espaço).
fn spm_piece_bytes(id: u32, data: &TokenData) -> Result<Vec<u8>, TokenizerError> {
    match data.token_type {
        TokenType::Normal => Ok(data.text.replace(ESCAPED_SPACE, " ").into_bytes()),
        TokenType::UserDefined => Ok(data.text.as_bytes().to_vec()),
        TokenType::Byte => Ok(vec![byte_from_text(id, &data.text)?]),
        TokenType::Control | TokenType::Unknown | TokenType::Unused | TokenType::Undefined => {
            Ok(Vec::new())
        }
    }
}

/// Bytes de um token no vocabulário BPE (decodificação do alfabeto de bytes).
fn bpe_piece_bytes(id: u32, data: &TokenData) -> Result<Vec<u8>, TokenizerError> {
    match data.token_type {
        TokenType::Normal => Ok(decode_bpe_text(&data.text)),
        TokenType::UserDefined => Ok(data.text.as_bytes().to_vec()),
        TokenType::Byte => Ok(vec![byte_from_text(id, &data.text)?]),
        TokenType::Control | TokenType::Unknown | TokenType::Unused | TokenType::Undefined => {
            Ok(Vec::new())
        }
    }
}

/// Converte um texto no alfabeto de bytes do GPT-2 de volta para bytes.
///
/// Caracteres fora do alfabeto são mantidos como UTF-8, em vez de virarem o
/// marcador de erro do llama.cpp (`[UNK_BYTE_0x...]`).
fn decode_bpe_text(text: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(text.len());
    for c in text.chars() {
        match bytes::char_to_byte(c) {
            Some(byte) => bytes.push(byte),
            None => {
                let mut buffer = [0u8; 4];
                bytes.extend_from_slice(c.encode_utf8(&mut buffer).as_bytes());
            }
        }
    }
    bytes
}

/// Extrai o valor do byte de um token no formato `<0xXX>`.
fn byte_from_text(id: u32, text: &str) -> Result<u8, TokenizerError> {
    let bytes = text.as_bytes();
    if bytes.len() == 6 && bytes.starts_with(b"<0x") && bytes[5] == b'>' {
        let hex = &text[3..5];
        if let Ok(value) = u8::from_str_radix(hex, 16) {
            return Ok(value);
        }
    }
    Err(TokenizerError::InvalidByteToken(id))
}
