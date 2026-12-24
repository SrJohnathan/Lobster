//! Particionamento do texto em fragmentos de texto e tokens especiais.

use crate::token_type::TokenType;
use crate::vocab::Vocab;

/// Pedaço do texto de entrada após separar tokens especiais.
pub(crate) enum Fragment<'a> {
    /// Trecho de texto comum a ser tokenizado.
    Text(&'a str),
    /// Token especial já reconhecido, como um token de controle ou definido pelo usuário.
    Token(u32),
}

/// Separa do texto os tokens especiais presentes no vocabulário.
///
/// Reproduz `tokenizer_st_partition` do llama.cpp: tokens de controle e
/// desconhecidos só são reconhecidos quando `parse_special` é verdadeiro;
/// tokens definidos pelo usuário são sempre separados. Tokens mais longos são
/// processados primeiro para que correspondências maiores tenham prioridade.
pub(crate) fn partition<'a>(
    text: &'a str,
    special_tokens: &[u32],
    vocab: &Vocab,
    parse_special: bool,
) -> Vec<Fragment<'a>> {
    let mut fragments = Vec::new();
    if text.is_empty() {
        return fragments;
    }
    fragments.push(Fragment::Text(text));

    for &id in special_tokens {
        let Some(data) = vocab.token(id) else {
            continue;
        };
        let is_control_or_unknown =
            matches!(data.token_type, TokenType::Control | TokenType::Unknown);
        if !parse_special && is_control_or_unknown {
            continue;
        }
        if data.text.is_empty() {
            continue;
        }

        let mut next = Vec::with_capacity(fragments.len());
        for fragment in fragments {
            match fragment {
                Fragment::Token(token) => next.push(Fragment::Token(token)),
                Fragment::Text(chunk) => split_text(chunk, &data.text, id, &mut next),
            }
        }
        fragments = next;
    }

    fragments
}

/// Quebra um trecho de texto nas ocorrências de `pattern`, emitindo o token `id`.
fn split_text<'a>(chunk: &'a str, pattern: &str, id: u32, out: &mut Vec<Fragment<'a>>) {
    let mut rest = chunk;
    while let Some(position) = rest.find(pattern) {
        let (before, matched_and_after) = rest.split_at(position);
        if !before.is_empty() {
            out.push(Fragment::Text(before));
        }
        out.push(Fragment::Token(id));
        rest = &matched_and_after[pattern.len()..];
    }
    if !rest.is_empty() {
        out.push(Fragment::Text(rest));
    }
}
