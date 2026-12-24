//! Codificação de bytes estilo GPT-2 usada pelo tokenizer BPE.
//!
//! Os bytes imprimíveis (0x21..=0x7E, 0xA1..=0xAC e 0xAE..=0xFF) viram o
//! próprio caractere; os demais são deslocados para U+0100 em diante, na ordem
//! crescente dos bytes, como em `unicode_byte_to_utf8` do llama.cpp.

use std::sync::OnceLock;

/// Indica se o byte é representado por si mesmo na codificação de bytes do GPT-2.
const fn identity_byte(byte: u8) -> bool {
    matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// Tabela byte -> caractere da codificação de bytes do GPT-2.
fn byte_to_char_table() -> &'static [char; 256] {
    static TABLE: OnceLock<[char; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = ['\0'; 256];
        let mut next = 256u32;
        for (index, slot) in table.iter_mut().enumerate() {
            let byte = index as u8;
            if identity_byte(byte) {
                *slot = char::from(byte);
            } else {
                *slot = char::from_u32(next).expect("ponto de código da tabela de bytes é válido");
                next += 1;
            }
        }
        table
    })
}

/// Converte um byte no caractere correspondente da codificação de bytes do GPT-2.
pub(crate) fn byte_to_char(byte: u8) -> char {
    byte_to_char_table()[usize::from(byte)]
}

/// Converte um caractere da codificação de bytes do GPT-2 de volta para o byte.
///
/// Retorna `None` quando o caractere não pertence à tabela.
pub(crate) fn char_to_byte(c: char) -> Option<u8> {
    let code = c as u32;
    if code <= 0xFF && identity_byte(code as u8) {
        return Some(code as u8);
    }
    if (256..324).contains(&code) {
        let target = code - 256;
        let mut seen = 0;
        for byte in 0..=255u8 {
            if !identity_byte(byte) {
                if seen == target {
                    return Some(byte);
                }
                seen += 1;
            }
        }
    }
    None
}

/// Codifica um pedaço de texto UTF-8 byte a byte no alfabeto do GPT-2.
pub(crate) fn byte_encode(word: &str) -> String {
    word.bytes().map(byte_to_char).collect()
}
