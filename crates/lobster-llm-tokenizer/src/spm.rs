//! Algoritmo de tokenização SentencePiece (SPM) compatível com o llama.cpp.
//!
//! O texto já chega com espaços convertidos para `▁` (U+2581) e com o prefixo
//! de espaço aplicado. Os símbolos são caracteres UTF-8 encadeados; pares
//! adjacentes cujo texto existe no vocabulário entram em uma fila de prioridade
//! por score, e o par de maior score é mesclado repetidamente. Símbolos que não
//! formam tokens no final são emitidos como tokens de byte (byte fallback).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::error::TokenizerError;
use crate::vocab::Vocab;

/// Símbolo na lista encadeada de caracteres do texto.
///
/// `len == 0` marca um símbolo já mesclado em outro. `start`/`len` são offsets
/// em bytes no texto escapado.
struct Symbol {
    prev: isize,
    next: isize,
    start: usize,
    len: usize,
}

/// Candidato de mesclagem de dois símbolos adjacentes.
struct Bigram {
    left: usize,
    right: usize,
    score: f32,
    size: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score
            && self.left == other.left
            && self.right == other.right
            && self.size == other.size
    }
}

impl Eq for Bigram {}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Maior score tem prioridade; em empate, o menor índice à esquerda vence.
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Tokeniza `text` (já escapado com `▁` e prefixado) e acrescenta os ids em `output`.
///
/// Retorna [`TokenizerError::MissingByteToken`] se um símbolo não puder ser
/// tokenizado e não houver token de byte para algum dos seus bytes.
pub(crate) fn tokenize(
    text: &str,
    vocab: &Vocab,
    output: &mut Vec<u32>,
) -> Result<(), TokenizerError> {
    let symbols = split_symbols(text);
    let mut queue = BinaryHeap::new();
    let mut rev_merge: HashMap<String, (usize, usize)> = HashMap::new();

    for right in 1..symbols.len() {
        try_add_bigram(
            right as isize - 1,
            right as isize,
            text,
            &symbols,
            vocab,
            &mut queue,
            &mut rev_merge,
        );
    }

    let mut symbols = symbols;
    while let Some(bigram) = queue.pop() {
        let left_len = symbols[bigram.left].len;
        let right_len = symbols[bigram.right].len;
        // Descarta candidatos obsoletos: algum símbolo já foi mesclado ou o
        // tamanho atual não corresponde mais ao par original.
        if left_len == 0 || right_len == 0 || left_len + right_len != bigram.size {
            continue;
        }

        symbols[bigram.left].len += right_len;
        symbols[bigram.right].len = 0;

        let right_next = symbols[bigram.right].next;
        symbols[bigram.left].next = right_next;
        if right_next >= 0 {
            symbols[right_next as usize].prev = bigram.left as isize;
        }

        let left_prev = symbols[bigram.left].prev;
        try_add_bigram(
            left_prev,
            bigram.left as isize,
            text,
            &symbols,
            vocab,
            &mut queue,
            &mut rev_merge,
        );
        try_add_bigram(
            bigram.left as isize,
            right_next,
            text,
            &symbols,
            vocab,
            &mut queue,
            &mut rev_merge,
        );
    }

    let mut current = 0isize;
    while current >= 0 {
        let index = current as usize;
        resegment(index, text, &symbols, vocab, &rev_merge, output)?;
        current = symbols[index].next;
    }

    Ok(())
}

/// Divide o texto em um símbolo por caractere UTF-8, ligando-os em lista dupla.
fn split_symbols(text: &str) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    for (start, ch) in text.char_indices() {
        let len = ch.len_utf8();
        let index = symbols.len() as isize;
        let next = if start + len == text.len() {
            -1
        } else {
            index + 1
        };
        symbols.push(Symbol {
            prev: index - 1,
            next,
            start,
            len,
        });
    }
    symbols
}

/// Tenta registrar a mesclagem de dois símbolos adjacentes, se o texto unido
/// existir no vocabulário.
#[allow(clippy::too_many_arguments)]
fn try_add_bigram(
    left: isize,
    right: isize,
    text: &str,
    symbols: &[Symbol],
    vocab: &Vocab,
    queue: &mut BinaryHeap<Bigram>,
    rev_merge: &mut HashMap<String, (usize, usize)>,
) {
    if left < 0 || right < 0 {
        return;
    }
    let left = left as usize;
    let right = right as usize;
    let left_symbol = &symbols[left];
    let right_symbol = &symbols[right];
    let end = right_symbol.start + right_symbol.len;
    let Some(merged) = text.get(left_symbol.start..end) else {
        return;
    };
    let Some(token) = vocab.token_to_id(merged) else {
        return;
    };
    if token as usize >= vocab.len() {
        return;
    }

    let score = vocab.token(token).map_or(0.0, |data| data.score);
    queue.push(Bigram {
        left,
        right,
        score,
        size: merged.len(),
    });
    rev_merge.insert(merged.to_owned(), (left, right));
}

/// Emite os tokens de um símbolo final; se o texto inteiro não for um token,
/// desfaz a mesclagem via `rev_merge` ou cai para byte fallback.
fn resegment(
    start_index: usize,
    text: &str,
    symbols: &[Symbol],
    vocab: &Vocab,
    rev_merge: &HashMap<String, (usize, usize)>,
    output: &mut Vec<u32>,
) -> Result<(), TokenizerError> {
    let mut todo = vec![start_index];
    while let Some(index) = todo.pop() {
        let symbol = &symbols[index];
        let piece = text
            .get(symbol.start..symbol.start + symbol.len)
            .unwrap_or("");

        if let Some(token) = vocab.token_to_id(piece) {
            output.push(token);
            continue;
        }

        if let Some(&(left, right)) = rev_merge.get(piece) {
            // Empilha a direita antes para processar a esquerda primeiro.
            todo.push(right);
            todo.push(left);
            continue;
        }

        for &byte in piece.as_bytes() {
            let token = vocab
                .byte_token(byte)
                .ok_or(TokenizerError::MissingByteToken(byte))?;
            output.push(token);
        }
    }
    Ok(())
}
