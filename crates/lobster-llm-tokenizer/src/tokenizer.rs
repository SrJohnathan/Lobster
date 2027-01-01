//! Tokenizer carregado a partir dos metadados de um arquivo GGUF.
//!
//! Suporta dois modelos de tokenizer:
//! - `tokenizer.ggml.model = "llama"` (SentencePiece), com normalização de
//!   espaços em `▁` (U+2581), prefixo de espaço, merge guloso por score e
//!   fallback de bytes;
//! - `tokenizer.ggml.model = "gpt2"` (BPE estilo GPT-2), com merges por rank,
//!   pré-tokenizadores `gpt-2`, `llama3` e `qwen2` e codificação de bytes.

use lobster_llm_gguf::GgufFile;

use crate::bpe::Bpe;
use crate::config::{self, PrependScheme};
use crate::error::TokenizerError;
use crate::pretok::PreTokenizer;
use crate::token_type::TokenType;
use crate::vocab::Vocab;
use crate::{decode, encode};

/// Tokenizer imutável após o carregamento.
///
/// Pode ser compartilhado entre threads. Os ids retornados por
/// [`encode`](Self::encode) seguem a mesma numeração do vocabulário do GGUF.
pub struct Tokenizer {
    pub(crate) vocab: Vocab,
    pub(crate) bos_id: Option<u32>,
    pub(crate) eos_id: Option<u32>,
    unk_id: Option<u32>,
    pad_id: Option<u32>,
    pub(crate) add_bos: bool,
    pub(crate) add_eos: bool,
    /// Tokens de controle, desconhecidos e definidos pelo usuário, ordenados
    /// por comprimento decrescente para particionamento.
    pub(crate) special_tokens: Vec<u32>,
    pub(crate) kind: TokenizerKind,
}

/// Configuração específica do tokenizer SentencePiece.
pub(crate) struct SpmConfig {
    pub(crate) add_space_prefix: bool,
    pub(crate) prepend_scheme: PrependScheme,
}

/// Variante do tokenizer carregada do GGUF.
pub(crate) enum TokenizerKind {
    /// SentencePiece (`model = "llama"`).
    Spm(SpmConfig),
    /// BPE estilo GPT-2 (`model = "gpt2"`).
    Bpe(Bpe),
}

impl Tokenizer {
    /// Carrega o tokenizer a partir dos metadados de um arquivo GGUF.
    ///
    /// Suporta `tokenizer.ggml.model = "llama"` (SentencePiece) e `"gpt2"`
    /// (BPE, com pré-tokenizadores `gpt-2`, `llama3` e `qwen2` e seus aliases).
    /// Outros modelos retornam [`TokenizerError::UnsupportedModel`] e
    /// pré-tokenizadores BPE desconhecidos retornam
    /// [`TokenizerError::UnsupportedPreTokenizer`].
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, TokenizerError> {
        let metadata = gguf.metadata();
        let model = metadata
            .get_str("tokenizer.ggml.model")
            .ok_or(TokenizerError::MissingMetadata("tokenizer.ggml.model"))?;

        // Padrões de ids especiais de cada modelo, como no llama.cpp.
        let (bos_default, eos_default, unk_default) = match model {
            "llama" => (Some(1), Some(2), Some(0)),
            "gpt2" => (Some(11), Some(11), None),
            "gemma4" => (None, None, None),
            other => return Err(TokenizerError::UnsupportedModel(other.to_owned())),
        };

        let vocab = Vocab::from_gguf(gguf)?;
        let vocab_len = vocab.len();

        let (kind, default_add_bos) = match model {
            "llama" => {
                let add_space_prefix =
                    config::flag(metadata, "tokenizer.ggml.add_space_prefix", true)?;
                let prepend_scheme = config::parse_prepend_scheme(metadata)?;
                let config = SpmConfig {
                    add_space_prefix,
                    prepend_scheme,
                };
                (TokenizerKind::Spm(config), true)
            }
            "gemma4" => {
                let bpe = Bpe::from_gguf(gguf, PreTokenizer::Gemma4, false)?;
                (TokenizerKind::Bpe(bpe), true)
            }
            _ => {
                let pre_name = metadata.get_str("tokenizer.ggml.pre").unwrap_or("default");
                let pre = config::parse_pre(pre_name)?;
                let bpe = Bpe::from_gguf(gguf, pre.pre, pre.ignore_merges)?;
                (TokenizerKind::Bpe(bpe), pre.add_bos_default)
            }
        };

        let bos_id = config::token_id(
            metadata,
            "tokenizer.ggml.bos_token_id",
            bos_default,
            vocab_len,
        )?;
        let eos_id = config::token_id(
            metadata,
            "tokenizer.ggml.eos_token_id",
            eos_default,
            vocab_len,
        )?;
        let unk_id = config::token_id(
            metadata,
            "tokenizer.ggml.unknown_token_id",
            unk_default,
            vocab_len,
        )?;
        let pad_id =
            config::token_id(metadata, "tokenizer.ggml.padding_token_id", None, vocab_len)?;

        let add_bos = config::flag(metadata, "tokenizer.ggml.add_bos_token", default_add_bos)?;
        let add_eos = config::flag(metadata, "tokenizer.ggml.add_eos_token", false)?;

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
            special_tokens,
            kind,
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

    /// Ids que encerram a geração (EOG): o EOS dos metadados mais os
    /// marcadores de fim de turno conhecidos presentes no vocabulário.
    ///
    /// Modelos ChatML como o Qwen declaram `<|endoftext|>` como EOS, mas
    /// quem encerra o turno é `<|im_end|>`; sem ele na lista a geração
    /// continua depois da resposta cuspindo tokens especiais.
    #[must_use]
    pub fn eog_token_ids(&self) -> Vec<u32> {
        const EOG_TEXTS: &[&str] = &[
            "<|im_end|>",
            "<|endoftext|>",
            "<end_of_turn>",
            "<|eot_id|>",
            "</s>",
        ];
        let mut ids: Vec<u32> = self.eos_id.into_iter().collect();
        for id in &self.special_tokens {
            if let Some(data) = self.vocab.token(*id) {
                if EOG_TEXTS.contains(&data.text.as_str()) && !ids.contains(id) {
                    ids.push(*id);
                }
            }
        }
        ids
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
        encode::encode(self, text, add_special, false)
    }

    /// Codifica `text` reconhecendo também tokens de controle no texto
    /// (`parse_special = true` no llama.cpp).
    pub fn encode_with_special(
        &self,
        text: &str,
        add_special: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        encode::encode(self, text, add_special, true)
    }

    /// Decodifica ids de token em texto UTF-8.
    ///
    /// Tokens de controle e desconhecidos são omitidos; o espaço inicial do
    /// primeiro pedaço é removido quando o modelo usa prefixo de espaço (SPM),
    /// com a mesma regra de `llama_detokenize` com `remove_special = true`.
    ///
    /// Retorna [`TokenizerError::InvalidUtf8`] se os bytes não formarem UTF-8.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let bytes = decode::decode_bytes(self, ids)?;
        String::from_utf8(bytes).map_err(|_| TokenizerError::InvalidUtf8)
    }

    /// Decodifica ids preservando o texto de tokens de controle e desconhecidos.
    ///
    /// Diferente de [`decode`](Self::decode), mantém marcadores como
    /// `response`, `[|im_start|]`, `[|im_end|]` e `[tool_call]` no texto.
    /// BOS/EOS nas pontas continuam removidos quando configurados.
    ///
    /// Retorna [`TokenizerError::InvalidUtf8`] se os bytes não formarem UTF-8.
    pub fn decode_preserving_special(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let bytes = decode::decode_bytes_preserving_special(self, ids)?;
        String::from_utf8(bytes).map_err(|_| TokenizerError::InvalidUtf8)
    }

    /// Decodifica ids de token em bytes brutos, sem exigir UTF-8 válido.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        decode::decode_bytes(self, ids)
    }
}
