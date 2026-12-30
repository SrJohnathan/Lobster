//! Decodificação base64 padrão (RFC 4648) para data URLs de imagem.

/// Decodifica base64 padrão com padding `=`, ignorando espaços em branco.
///
/// # Errors
///
/// Retorna mensagem quando o comprimento, o padding ou um caractere são
/// inválidos.
pub(crate) fn decode(input: &str) -> Result<Vec<u8>, String> {
    let cleaned: Vec<u8> = input
        .bytes()
        .filter(|byte| !byte.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return Err("base64 vazio".to_owned());
    }
    if cleaned.len() % 4 != 0 {
        return Err("base64 com comprimento inválido".to_owned());
    }
    let chunks = cleaned.len() / 4;
    let mut out = Vec::with_capacity(chunks * 3);
    for (chunk_index, chunk) in cleaned.chunks(4).enumerate() {
        let last = chunk_index + 1 == chunks;
        let mut values = [0u8; 4];
        let mut padding = 0usize;
        for (index, &byte) in chunk.iter().enumerate() {
            if byte == b'=' {
                let valid = last && index >= 2 && (index == 2 && chunk[3] == b'=' || index == 3);
                if !valid {
                    return Err("padding base64 inválido".to_owned());
                }
                padding += 1;
                values[index] = 0;
            } else {
                if padding > 0 {
                    return Err("padding base64 inválido".to_owned());
                }
                values[index] =
                    value(byte).ok_or_else(|| "caractere base64 inválido".to_owned())?;
            }
        }
        out.push((values[0] << 2) | (values[1] >> 4));
        if padding < 2 {
            out.push((values[1] << 4) | (values[2] >> 2));
        }
        if padding < 1 {
            out.push((values[2] << 6) | values[3]);
        }
    }
    Ok(out)
}

// Valor de 6 bits de um caractere do alfabeto base64 padrão.
fn value(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::decode;

    #[test]
    fn decodifica_com_e_sem_padding() {
        assert_eq!(decode("TWFu").expect("sem padding"), b"Man");
        assert_eq!(decode("TWE=").expect("um padding"), b"Ma");
        assert_eq!(decode("TQ==").expect("dois paddings"), b"M");
        assert_eq!(decode("TW Fu\n").expect("espaço"), b"Man");
    }

    #[test]
    fn rejeita_entrada_invalida() {
        assert!(decode("").is_err());
        assert!(decode("TWE").is_err());
        assert!(decode("T===").is_err());
        assert!(decode("TW=A").is_err());
        assert!(decode("****").is_err());
    }
}
