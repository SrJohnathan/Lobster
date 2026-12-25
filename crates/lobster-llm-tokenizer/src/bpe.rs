//! Tokenizer BPE estilo GPT-2: mesclagens por rank e fallback de bytes.
//!
//! Reproduz `llm_tokenizer_bpe_session` do llama.cpp: cada pedaço do
//! pré-tokenizador é codificado byte a byte no alfabeto do GPT-2, dividido em
//! símbolos por caractere e mesclado guloso pelo menor rank de merge.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use lobster_llm_gguf::{ArrayValue, GgufFile};

use crate::bytes;
use crate::error::TokenizerError;
use crate::pretok::{self, PreTokenizer};
use crate::vocab::Vocab;

/// Chave do array de merges BPE no GGUF.
const MERGES_KEY: &str = "tokenizer.ggml.merges";

/// Estado do tokenizer BPE carregado do GGUF.
pub(crate) struct Bpe {
    /// Rank de cada par `(esquerda, direita)`; menor rank vence a mesclagem.
    merges: HashMap<String, HashMap<String, usize>>,
    pre: PreTokenizer,
    /// Quando verdadeiro, um pedaço que já existe inteiro no vocabulário não é mesclado.
    ignore_merges: bool,
}

/// Símbolo da cadeia de mesclagem, com o intervalo de bytes dentro do pedaço.
#[derive(Debug, Clone, Copy)]
struct Symbol {
    prev: isize,
    next: isize,
    start: usize,
    len: usize,
}

/// Candidato de mesclagem na fila de prioridade.
///
/// A ordenação derivada (rank, left, ...) faz `BinaryHeap<Reverse<_>>` retornar
/// sempre o menor rank e, em empate, o menor índice esquerdo, como no llama.cpp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Bigram {
    rank: usize,
    left: usize,
    right: usize,
    size: usize,
}

impl Bpe {
    /// Indica se o vocabulário usa espaços escapados e caracteres Unicode diretos.
    pub(crate) fn is_metaspace(&self) -> bool {
        self.pre == PreTokenizer::Gemma4
    }

    /// Carrega os merges BPE e a configuração do pré-tokenizador.
    ///
    /// Retorna [`TokenizerError::MissingMetadata`] se `tokenizer.ggml.merges`
    /// não existir e [`TokenizerError::InvalidMetadataType`] se não for um
    /// array de strings.
    pub(crate) fn from_gguf(
        gguf: &GgufFile,
        pre: PreTokenizer,
        ignore_merges: bool,
    ) -> Result<Self, TokenizerError> {
        let metadata = gguf.metadata();
        let value = metadata
            .get(MERGES_KEY)
            .ok_or(TokenizerError::MissingMetadata(MERGES_KEY))?;
        let entries = value.as_array().and_then(ArrayValue::as_strings).ok_or(
            TokenizerError::InvalidMetadataType {
                key: MERGES_KEY,
                expected: "array de strings",
            },
        )?;

        let mut merges: HashMap<String, HashMap<String, usize>> = HashMap::new();
        for (rank, merge) in entries.iter().enumerate() {
            let (left, right) = split_merge(merge);
            merges
                .entry(left.to_owned())
                .or_default()
                .insert(right.to_owned(), rank);
        }

        Ok(Self {
            merges,
            pre,
            ignore_merges,
        })
    }

    /// Tokeniza um fragmento de texto comum, emitindo os ids em `output`.
    pub(crate) fn tokenize(&self, text: &str, vocab: &Vocab, output: &mut Vec<u32>) {
        if self.is_metaspace() {
            let escaped = text.replace(' ', "▁");
            for word in pretok::split(self.pre, &escaped) {
                if word.chars().all(|c| matches!(c, '\r' | '\n')) {
                    if let Some(id) = vocab.token_to_id(&word) {
                        output.push(id);
                        continue;
                    }
                }
                self.encode_word(&word, vocab, output);
            }
            return;
        }
        for word in pretok::split(self.pre, text) {
            let encoded = bytes::byte_encode(&word);
            self.encode_word(&encoded, vocab, output);
        }
    }

    /// Mescla um pedaço já codificado byte a byte e emite os tokens finais.
    fn encode_word(&self, word: &str, vocab: &Vocab, output: &mut Vec<u32>) {
        if self.ignore_merges {
            if let Some(id) = vocab.token_to_id(word) {
                output.push(id);
                return;
            }
        }

        let mut symbols: Vec<Symbol> = Vec::new();
        for (start, ch) in word.char_indices() {
            let index = symbols.len();
            let prev = match index.checked_sub(1) {
                Some(previous) => previous as isize,
                None => -1,
            };
            if prev >= 0 {
                symbols[previous_index(prev)].next = index as isize;
            }
            symbols.push(Symbol {
                prev,
                next: -1,
                start,
                len: ch.len_utf8(),
            });
        }

        let mut heap = BinaryHeap::new();
        for right in 1..symbols.len() {
            self.add_bigram(
                &symbols,
                word,
                (right - 1) as isize,
                right as isize,
                &mut heap,
            );
        }

        while let Some(Reverse(bigram)) = heap.pop() {
            let left = bigram.left;
            let right = bigram.right;
            if symbols[left].len == 0
                || symbols[right].len == 0
                || symbols[left].len + symbols[right].len != bigram.size
            {
                continue;
            }

            let left_prev = symbols[left].prev;
            let right_next = symbols[right].next;
            symbols[left].len += symbols[right].len;
            symbols[left].next = right_next;
            symbols[right].len = 0;
            if right_next >= 0 {
                symbols[previous_index(right_next)].prev = left as isize;
            }
            self.add_bigram(&symbols, word, left_prev, left as isize, &mut heap);
            self.add_bigram(&symbols, word, left as isize, right_next, &mut heap);
        }

        for symbol in &symbols {
            if symbol.len == 0 {
                continue;
            }
            let piece = &word[symbol.start..symbol.start + symbol.len];
            if let Some(id) = vocab.token_to_id(piece) {
                output.push(id);
            } else {
                if self.is_metaspace() {
                    push_raw_byte_tokens(piece, vocab, output);
                } else {
                    push_byte_tokens(piece, vocab, output);
                }
            }
        }
    }

    /// Consulta o rank do par e o insere na fila, quando existir.
    fn add_bigram(
        &self,
        symbols: &[Symbol],
        word: &str,
        left: isize,
        right: isize,
        heap: &mut BinaryHeap<Reverse<Bigram>>,
    ) {
        if left < 0 || right < 0 {
            return;
        }
        let left_symbol = &symbols[previous_index(left)];
        let right_symbol = &symbols[previous_index(right)];
        let left_text = &word[left_symbol.start..left_symbol.start + left_symbol.len];
        let right_text = &word[right_symbol.start..right_symbol.start + right_symbol.len];
        let Some(rank) = self
            .merges
            .get(left_text)
            .and_then(|rights| rights.get(right_text))
            .copied()
        else {
            return;
        };
        heap.push(Reverse(Bigram {
            rank,
            left: previous_index(left),
            right: previous_index(right),
            size: left_symbol.len + right_symbol.len,
        }));
    }
}

/// Converte um índice `isize` não negativo em `usize`.
fn previous_index(index: isize) -> usize {
    debug_assert!(index >= 0);
    index as usize
}

/// Emite o fallback de bytes de um pedaço ausente do vocabulário.
///
/// Cada byte é mapeado para seu caractere no alfabeto GPT-2 e procurado como
/// token de um caractere; bytes sem token são ignorados, como no llama.cpp.
fn push_byte_tokens(piece: &str, vocab: &Vocab, output: &mut Vec<u32>) {
    for byte in piece.bytes() {
        let mut buffer = [0u8; 4];
        let single = bytes::byte_to_char(byte).encode_utf8(&mut buffer);
        if let Some(id) = vocab.token_to_id(single) {
            output.push(id);
        }
    }
}

// Gemma 4 representa bytes ausentes por tokens no formato <0xXX>.
fn push_raw_byte_tokens(piece: &str, vocab: &Vocab, output: &mut Vec<u32>) {
    for byte in piece.bytes() {
        if let Some(id) = vocab.token_to_id(&format!("<0x{byte:02X}>")) {
            output.push(id);
        }
    }
}

/// Separa um merge `"esquerda direita"` no primeiro espaço após o início.
///
/// Reproduz `strchr(word + 1, ' ')`: um espaço no primeiro byte não é tratado
/// como separador e um merge sem espaço tem lado direito vazio.
fn split_merge(merge: &str) -> (&str, &str) {
    let bytes = merge.as_bytes();
    match bytes
        .get(1..)
        .and_then(|rest| rest.iter().position(|&byte| byte == b' '))
    {
        Some(relative) => {
            let index = relative + 1;
            (&merge[..index], &merge[index + 1..])
        }
        None => (merge, ""),
    }
}
