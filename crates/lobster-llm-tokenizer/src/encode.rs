//! Codificação de texto em ids de token para SPM e BPE.

use crate::config::PrependScheme;
use crate::error::TokenizerError;
use crate::special::{self, Fragment};
use crate::spm;
use crate::tokenizer::{SpmConfig, Tokenizer, TokenizerKind};

/// Símbolo usado pelo SentencePiece para representar espaços (U+2581).
const ESCAPED_SPACE: &str = "\u{2581}";

/// Implementação comum de `encode` e `encode_with_special`.
///
/// Separa tokens especiais, adiciona BOS/EOS conforme a configuração e aplica
/// o algoritmo do tipo de tokenizer (SentencePiece ou BPE).
pub(crate) fn encode(
    tokenizer: &Tokenizer,
    text: &str,
    add_special: bool,
    parse_special: bool,
) -> Result<Vec<u32>, TokenizerError> {
    let fragments = special::partition(
        text,
        &tokenizer.special_tokens,
        &tokenizer.vocab,
        parse_special,
    );
    let mut output = Vec::new();

    if add_special && tokenizer.add_bos {
        output.push(tokenizer.bos_id.ok_or(TokenizerError::MissingBosToken)?);
    }

    match &tokenizer.kind {
        TokenizerKind::Spm(config) => encode_spm(config, &fragments, tokenizer, &mut output)?,
        TokenizerKind::Bpe(bpe) => {
            for fragment in fragments {
                match fragment {
                    Fragment::Token(id) => output.push(id),
                    Fragment::Text(chunk) => bpe.tokenize(chunk, &tokenizer.vocab, &mut output),
                }
            }
        }
    }

    if add_special && tokenizer.add_eos {
        output.push(tokenizer.eos_id.ok_or(TokenizerError::MissingEosToken)?);
    }
    Ok(output)
}

/// Codifica os fragmentos com o algoritmo SentencePiece (`model = "llama"`).
fn encode_spm(
    config: &SpmConfig,
    fragments: &[Fragment<'_>],
    tokenizer: &Tokenizer,
    output: &mut Vec<u32>,
) -> Result<(), TokenizerError> {
    let prepend_first = config.prepend_scheme == PrependScheme::First;
    let mut prepend_space = config.add_space_prefix;

    for fragment in fragments {
        match fragment {
            Fragment::Token(id) => {
                output.push(*id);
                prepend_space = config.add_space_prefix && !prepend_first;
            }
            Fragment::Text(chunk) => {
                let mut escaped = chunk.replace(' ', ESCAPED_SPACE);
                if prepend_space && (!prepend_first || !escaped.starts_with(ESCAPED_SPACE)) {
                    escaped.insert_str(0, ESCAPED_SPACE);
                }
                spm::tokenize(&escaped, &tokenizer.vocab, output)?;
                prepend_space = false;
            }
        }
    }
    Ok(())
}
