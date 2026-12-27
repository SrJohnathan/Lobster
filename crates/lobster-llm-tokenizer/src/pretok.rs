//! Pré-tokenizadores BPE e codificação de bytes estilo GPT-2.
//!
//! Os algoritmos de divisão são portes diretos de `unicode_split_gpt2`,
//! `unicode_split_llama3`, `unicode_split_qwen2` e `unicode_split_qwen35` do
//! `llama.cpp` (MIT), que operam sobre pontos de código Unicode em vez de
//! expressões regulares.

use unicode_general_category::{GeneralCategory, get_general_category};

/// Pré-tokenizador aplicado antes das mesclagens BPE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreTokenizer {
    /// Padrão GPT-2: contrações, ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`, `\s+`.
    Gpt2,
    /// Padrão LLaMA 3: contrações sem caixa, `[^\r\n\p{L}\p{N}]?\p{L}+`, `\p{N}{1,3}`, pontuação e espaços.
    Llama3,
    /// Padrão Qwen 2: igual ao LLaMA 3, mas cada dígito é um pedaço separado.
    Qwen2,
    /// Padrão Qwen 3.5/4: como o Qwen 2, mas letras incluem marcas combinantes
    /// (`\p{M}`) e a pontuação as exclui.
    Qwen35,
    /// Gemma 4 usa BPE com espaços escapados e separação de quebras de linha.
    Gemma4,
}

/// Propriedades de um caractere usadas pelos padrões de pré-tokenização.
#[derive(Debug, Clone, Copy)]
struct Kind {
    letter: bool,
    mark: bool,
    number: bool,
    whitespace: bool,
}

/// Classifica um caractere nas categorias usadas pelos padrões (`\p{L}`, `\p{N}`, `\s`).
fn kind(c: char) -> Kind {
    use GeneralCategory::{
        DecimalNumber, EnclosingMark, LetterNumber, LowercaseLetter, ModifierLetter,
        NonspacingMark, OtherLetter, OtherNumber, SpacingMark, TitlecaseLetter, UppercaseLetter,
    };
    let category = get_general_category(c);
    Kind {
        letter: matches!(
            category,
            UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
        ),
        mark: matches!(category, NonspacingMark | SpacingMark | EnclosingMark),
        number: matches!(category, DecimalNumber | LetterNumber | OtherNumber),
        whitespace: c.is_whitespace(),
    }
}

/// Indica se o caractere conta como letra no pré-tokenizador (`\p{M}` opcional).
fn is_letter(k: Kind, marks: bool) -> bool {
    k.letter || (marks && k.mark)
}

/// Divide `text` em pedaços segundo o pré-tokenizador escolhido.
pub(crate) fn split(pre: PreTokenizer, text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    match pre {
        PreTokenizer::Gpt2 => split_gpt2(&chars),
        PreTokenizer::Llama3 => split_llama_like(&chars, false, false),
        PreTokenizer::Qwen2 => split_llama_like(&chars, true, false),
        PreTokenizer::Qwen35 => split_llama_like(&chars, true, true),
        PreTokenizer::Gemma4 => split_gemma4(&chars),
    }
}

// Preserva o texto inteiro entre sequências de CR/LF.
fn split_gemma4(chars: &[char]) -> Vec<String> {
    let mut words = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let newline = matches!(chars[start], '\r' | '\n');
        let mut end = start + 1;
        while end < chars.len() && matches!(chars[end], '\r' | '\n') == newline {
            end += 1;
        }
        push_word(&mut words, chars, start, end);
        start = end;
    }
    words
}
/// Anexa `chars[start..end]` à lista de pedaços quando o intervalo não é vazio.
fn push_word(words: &mut Vec<String>, chars: &[char], start: usize, end: usize) {
    if end > start {
        words.push(chars[start..end].iter().collect());
    }
}

/// Classifica o caractere na posição `index`, se existir.
fn kind_at(chars: &[char], index: usize) -> Option<Kind> {
    chars.get(index).map(|&c| kind(c))
}

/// Dobra um caractere para comparar contra as contrações inglesas.
///
/// O `U+017F` (s longo) dobra para `s`, como em `unicode_fold_contraction`.
fn fold_contraction(c: char) -> char {
    if c == '\u{017F}' {
        return 's';
    }
    c.to_lowercase().next().unwrap_or(c)
}

/// Verifica se a posição inicia uma contração inglesa (`'s`, `'re`, ...).
///
/// Retorna o comprimento em caracteres da contração, quando reconhecida.
fn contraction_len(chars: &[char], pos: usize, fold: bool) -> Option<usize> {
    if chars[pos] != '\'' || pos + 1 >= chars.len() {
        return None;
    }
    let fold_char = |c: char| if fold { fold_contraction(c) } else { c };
    let next = fold_char(chars[pos + 1]);
    if matches!(next, 's' | 't' | 'm' | 'd') {
        return Some(2);
    }
    if pos + 2 < chars.len() {
        let next_next = fold_char(chars[pos + 2]);
        if (next == 'r' && next_next == 'e')
            || (next == 'v' && next_next == 'e')
            || (next == 'l' && next_next == 'l')
        {
            return Some(3);
        }
    }
    None
}

/// Padrão GPT-2: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
fn split_gpt2(chars: &[char]) -> Vec<String> {
    let mut words = Vec::new();
    let mut pos = 0;
    while pos < chars.len() {
        if let Some(len) = contraction_len(chars, pos, false) {
            push_word(&mut words, chars, pos, pos + len);
            pos += len;
            continue;
        }
        let c = chars[pos];
        let base = kind(c);
        let target = if c == ' ' {
            kind_at(chars, pos + 1)
        } else {
            Some(base)
        };
        if let Some(k) = target {
            let mut end = pos + usize::from(c == ' ');
            if k.letter {
                while kind_at(chars, end).is_some_and(|f| f.letter) {
                    end += 1;
                }
                push_word(&mut words, chars, pos, end);
                pos = end;
                continue;
            }
            if k.number {
                while kind_at(chars, end).is_some_and(|f| f.number) {
                    end += 1;
                }
                push_word(&mut words, chars, pos, end);
                pos = end;
                continue;
            }
            if !(k.whitespace || k.letter || k.number) {
                while kind_at(chars, end).is_some_and(|f| !(f.whitespace || f.letter || f.number)) {
                    end += 1;
                }
                push_word(&mut words, chars, pos, end);
                pos = end;
                continue;
            }
        }
        let (end, consumed) = whitespace_split(chars, pos, false);
        push_word(&mut words, chars, pos, end);
        pos += consumed;
    }
    words
}

/// Padrões LLaMA 3, Qwen 2 e Qwen 3.5/4 (mesma estrutura, com números
/// agrupados ou não e marcas combinantes dentro ou fora das letras).
fn split_llama_like(chars: &[char], single_digits: bool, marks: bool) -> Vec<String> {
    let mut words = Vec::new();
    let mut pos = 0;
    while pos < chars.len() {
        if let Some(len) = contraction_len(chars, pos, true) {
            push_word(&mut words, chars, pos, pos + len);
            pos += len;
            continue;
        }
        let c = chars[pos];
        let base = kind(c);
        let next_letter = kind_at(chars, pos + 1).is_some_and(|f| is_letter(f, marks));
        if !(c == '\r' || c == '\n' || base.number) && (is_letter(base, marks) || next_letter) {
            let mut end = pos + 1;
            while kind_at(chars, end).is_some_and(|f| is_letter(f, marks)) {
                end += 1;
            }
            push_word(&mut words, chars, pos, end);
            pos = end;
            continue;
        }
        if base.number {
            if single_digits {
                push_word(&mut words, chars, pos, pos + 1);
                pos += 1;
            } else {
                let mut end = pos;
                let mut chunk_start = pos;
                while kind_at(chars, end).is_some_and(|f| f.number) {
                    end += 1;
                    if end - chunk_start >= 3 {
                        push_word(&mut words, chars, chunk_start, end);
                        chunk_start = end;
                    }
                }
                push_word(&mut words, chars, chunk_start, end);
                pos = end;
            }
            continue;
        }
        let target = if c == ' ' {
            kind_at(chars, pos + 1)
        } else {
            Some(base)
        };
        if let Some(k) = target {
            if !(k.whitespace || is_letter(k, marks) || k.number) {
                let mut end = pos + usize::from(c == ' ');
                while kind_at(chars, end)
                    .is_some_and(|f| !(f.whitespace || is_letter(f, marks) || f.number))
                {
                    end += 1;
                }
                while end < chars.len() && (chars[end] == '\r' || chars[end] == '\n') {
                    end += 1;
                }
                push_word(&mut words, chars, pos, end);
                pos = end;
                continue;
            }
        }
        let (end, consumed) = whitespace_split(chars, pos, true);
        push_word(&mut words, chars, pos, end);
        pos += consumed;
    }
    words
}

/// Trata uma sequência de espaços no início de `pos`.
///
/// Retorna o fim do pedaço e quantos caracteres foram consumidos. Segue
/// `\s*[\r\n]+|\s+(?!\S)|\s+`: quebras de linha absorvem os espaços anteriores;
/// caso contrário, um espaço final fica para o próximo pedaço quando há texto
/// depois da sequência.
fn whitespace_split(chars: &[char], pos: usize, newlines: bool) -> (usize, usize) {
    let mut count = 0;
    let mut last_newline_end = 0;
    while let Some(k) = kind_at(chars, pos + count) {
        if !k.whitespace {
            break;
        }
        if newlines && (chars[pos + count] == '\r' || chars[pos + count] == '\n') {
            last_newline_end = pos + count + 1;
        }
        count += 1;
    }
    if newlines && last_newline_end > 0 {
        return (last_newline_end, last_newline_end - pos);
    }
    if count > 1 && pos + count < chars.len() {
        return (pos + count - 1, count - 1);
    }
    if count > 0 {
        return (pos + count, count);
    }
    (pos + 1, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Aplicação do pré-tokenizador escolhido sobre um texto.
    fn words(pre: PreTokenizer, text: &str) -> Vec<String> {
        split(pre, text)
    }

    #[test]
    fn qwen35_mantem_marcas_combinantes_junto_das_letras() {
        let text = "e\u{301}te";
        assert_eq!(words(PreTokenizer::Qwen35, text), vec![text.to_string()]);
        // No Qwen 2 a marca não é letra: ela entra como prefixo opcional do
        // pedaço de letras seguinte, como na expressão regular do llama.cpp.
        assert_eq!(
            words(PreTokenizer::Qwen2, text),
            vec!["e".to_string(), "\u{301}te".to_string()]
        );
    }

    #[test]
    fn qwen35_separa_digitos_espacos_e_pontuacao_como_o_qwen2() {
        let pre = PreTokenizer::Qwen35;
        assert_eq!(
            words(pre, "abc123"),
            vec!["abc", "1", "2", "3"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            words(pre, "hi there"),
            vec!["hi", " there"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            words(pre, "a. b"),
            vec!["a", ".", " b"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            words(pre, "fim!\r\nin\u{ed}cio"),
            vec!["fim", "!\r\n", "in\u{ed}cio"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            words(pre, "IT'S ok"),
            vec!["IT", "'S", " ok"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
    }
}
