//! Tokenizer SentencePiece carregado a partir de um arquivo GGUF.

use lobster_llm_gguf::GgufFile;

use crate::config::{self, PrependScheme};
use crate::error::TokenizerError;
use crate::special::{self, Fragment};
use crate::spm;
use crate::token_type::TokenType;
use crate::vocab::{TokenData, Vocab};

/// Símbolo usado pelo SentencePiece para representar espaços (U+2581).
const ESCAPED_SPACE: &str = "\u{2581}";

/// Tokenizer para modelos GGUF com vocabulário SentencePiece (`model = "llama"`).
///
/// O tokenizer é imutável após o carregamento e pode ser compartilhado entre
/// threads. Os ids retornados por [`encode`](Self::encode) seguem a mesma
/// numeração do vocabulário do GGUF.
pub struct Tokenizer {
    vocab: Vocab,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    unk_id: Option<u32>,
    pad_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,
    prepend_scheme: PrependScheme,
    /// Tokens de controle, desconhecidos e definidos pelo usuário, ordenados
    /// por comprimento decrescente para particionamento.
    special_tokens: Vec<u32>,
}

impl Tokenizer {
    /// Carrega o tokenizer a partir dos metadados de um arquivo GGUF.
    ///
    /// Suporta apenas `tokenizer.ggml.model = "llama"` (SentencePiece); outros
    /// modelos retornam [`TokenizerError::UnsupportedModel`].
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, TokenizerError> {
        let metadata = gguf.metadata();
        let model = metadata
            .get_str("tokenizer.ggml.model")
            .ok_or(TokenizerError::MissingMetadata("tokenizer.ggml.model"))?;
        if model != "llama" {
            return Err(TokenizerError::UnsupportedModel(model.to_owned()));
        }

        let vocab = Vocab::from_gguf(gguf)?;
        let vocab_len = vocab.len();

        let bos_id = config::token_id(metadata, "tokenizer.ggml.bos_token_id", Some(1), vocab_len)?;
        let eos_id = config::token_id(metadata, "tokenizer.ggml.eos_token_id", Some(2), vocab_len)?;
        let unk_id = config::token_id(
            metadata,
            "tokenizer.ggml.unknown_token_id",
            Some(0),
            vocab_len,
        )?;
        let pad_id =
            config::token_id(metadata, "tokenizer.ggml.padding_token_id", None, vocab_len)?;

        let add_bos = config::flag(metadata, "tokenizer.ggml.add_bos_token", true)?;
        let add_eos = config::flag(metadata, "tokenizer.ggml.add_eos_token", false)?;
        let add_space_prefix = config::flag(metadata, "tokenizer.ggml.add_space_prefix", true)?;
        let prepend_scheme = config::parse_prepend_scheme(metadata)?;

        let mut special_tokens: Vec<u32> = vocab
            .iter()
            .filter(|(_, data)| {
                matches!(
                    data.token_type,
                    TokenType::Control | TokenType::UserDefined | TokenType::Unknown
                )
            })
            .map(|(id, _)| id)
            .collect();
        special_tokens.sort_by_key(|&id| {
            std::cmp::Reverse(vocab.token(id).map_or(0, |data| data.text.len()))
        });

        Ok(Self {
            vocab,
            bos_id,
            eos_id,
            unk_id,
            pad_id,
            add_bos,
            add_eos,
            add_space_prefix,
            prepend_scheme,
            special_tokens,
        })
    }

    /// Quantidade de tokens no vocabulário.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Id do token de início de sequência, se definido.
    #[must_use]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_id
    }

    /// Id do token de fim de sequência, se definido.
    #[must_use]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_id
    }

    /// Id do token desconhecido, se definido.
    #[must_use]
    pub fn unk_token_id(&self) -> Option<u32> {
        self.unk_id
    }

    /// Id do token de padding, se definido.
    #[must_use]
    pub fn pad_token_id(&self) -> Option<u32> {
        self.pad_id
    }

    /// Texto associado a um token do vocabulário.
    #[must_use]
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.vocab.token(id).map(|data| data.text.as_str())
    }

    /// Tipo de um token do vocabulário.
    #[must_use]
    pub fn token_type(&self, id: u32) -> Option<TokenType> {
        self.vocab.token(id).map(|data| data.token_type)
    }

    /// Score (log-probabilidade) de um token do vocabulário.
    #[must_use]
    pub fn token_score(&self, id: u32) -> Option<f32> {
        self.vocab.token(id).map(|data| data.score)
    }

    /// Codifica `text` em ids de token, sem interpretar tokens especiais no texto.
    ///
    /// Quando `add_special` é verdadeiro, inclui BOS/EOS conforme os metadados do
    /// modelo. Este é o comportamento padrão do llama.cpp (`parse_special = false`).
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, TokenizerError> {
        self.encode_impl(text, add_special, false)
    }

    /// Codifica `text` reconhecendo também tokens de controle no texto
    /// (`parse_special = true` no llama.cpp).
    pub fn encode_with_special(
        &self,
        text: &str,
        add_special: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        self.encode_impl(text, add_special, true)
    }

    /// Decodifica ids de token em texto UTF-8.
    ///
    /// Tokens de controle e desconhecidos são omitidos; o espaço inicial do
    /// primeiro pedaço é removido quando o modelo usa prefixo de espaço, com a
    /// mesma regra de `llama_detokenize` com `remove_special = true`.
    ///
    /// Retorna [`TokenizerError::InvalidUtf8`] se os bytes não formarem UTF-8.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let bytes = self.decode_bytes(ids)?;
        String::from_utf8(bytes).map_err(|_| TokenizerError::InvalidUtf8)
    }

    /// Decodifica ids de token em bytes brutos, sem exigir UTF-8 válido.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut ids = ids;
        let mut remove_space = self.add_space_prefix;
        if self.add_bos && ids.first().copied() == self.bos_id {
            remove_space = false;
            ids = &ids[1..];
        }
        if self.add_eos && !ids.is_empty() && ids.last().copied() == self.eos_id {
            ids = &ids[..ids.len() - 1];
        }

        let mut bytes = Vec::new();
        for &id in ids {
            let data = self
                .vocab
                .token(id)
                .ok_or(TokenizerError::UnknownToken(id))?;
            let is_special = matches!(data.token_type, TokenType::Unknown | TokenType::Control);
            let mut piece = if is_special {
                Vec::new()
            } else {
                piece_bytes(id, data)?
            };
            if remove_space && piece.first() == Some(&b' ') {
                piece.remove(0);
            }
            remove_space = false;
            bytes.extend_from_slice(&piece);
        }
        Ok(bytes)
    }

    /// Implementação comum de `encode` e `encode_with_special`.
    fn encode_impl(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        let fragments = special::partition(text, &self.special_tokens, &self.vocab, parse_special);
        let mut output = Vec::new();

        if add_special && self.add_bos {
            output.push(self.bos_id.ok_or(TokenizerError::MissingBosToken)?);
        }

        let prepend_first = self.prepend_scheme == PrependScheme::First;
        let mut prepend_space = self.add_space_prefix;

        for fragment in fragments {
            match fragment {
                Fragment::Token(id) => {
                    output.push(id);
                    prepend_space = self.add_space_prefix && !prepend_first;
                }
                Fragment::Text(chunk) => {
                    let mut escaped = chunk.replace(' ', ESCAPED_SPACE);
                    if prepend_space && (!prepend_first || !escaped.starts_with(ESCAPED_SPACE)) {
                        escaped.insert_str(0, ESCAPED_SPACE);
                    }
                    spm::tokenize(&escaped, &self.vocab, &mut output)?;
                    prepend_space = false;
                }
            }
        }

        if add_special && self.add_eos {
            output.push(self.eos_id.ok_or(TokenizerError::MissingEosToken)?);
        }
        Ok(output)
    }
}

/// Produz os bytes de um pedaço de token normal, definido pelo usuário ou de byte.
fn piece_bytes(id: u32, data: &TokenData) -> Result<Vec<u8>, TokenizerError> {
    match data.token_type {
        TokenType::Normal => Ok(data.text.replace(ESCAPED_SPACE, " ").into_bytes()),
        TokenType::UserDefined => Ok(data.text.as_bytes().to_vec()),
        TokenType::Byte => Ok(vec![byte_from_text(id, &data.text)?]),
        TokenType::Control | TokenType::Unknown | TokenType::Unused | TokenType::Undefined => {
            Ok(Vec::new())
        }
    }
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
