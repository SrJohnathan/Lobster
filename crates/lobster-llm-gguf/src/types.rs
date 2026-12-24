//! Tipos de valor de metadados GGUF.

/// Tipos de valor armazenáveis nos metadados de um arquivo GGUF.
///
/// Os identificadores seguem `enum gguf_type` do gguf.h do ggml.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufType {
    /// Inteiro sem sinal de 8 bits (id 0).
    U8,
    /// Inteiro com sinal de 8 bits (id 1).
    I8,
    /// Inteiro sem sinal de 16 bits (id 2).
    U16,
    /// Inteiro com sinal de 16 bits (id 3).
    I16,
    /// Inteiro sem sinal de 32 bits (id 4).
    U32,
    /// Inteiro com sinal de 32 bits (id 5).
    I32,
    /// Ponto flutuante de 32 bits (id 6).
    F32,
    /// Booleano armazenado como um byte (id 7).
    Bool,
    /// String com comprimento prefixado em UTF-8 (id 8).
    String,
    /// Array homogêneo de valores escalares (id 9).
    Array,
    /// Inteiro sem sinal de 64 bits (id 10).
    U64,
    /// Inteiro com sinal de 64 bits (id 11).
    I64,
    /// Ponto flutuante de 64 bits (id 12).
    F64,
}

impl GgufType {
    /// Converte o identificador numérico do GGUF no tipo correspondente.
    ///
    /// Retorna `None` para identificadores desconhecidos.
    #[must_use]
    pub fn from_u32(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::U8),
            1 => Some(Self::I8),
            2 => Some(Self::U16),
            3 => Some(Self::I16),
            4 => Some(Self::U32),
            5 => Some(Self::I32),
            6 => Some(Self::F32),
            7 => Some(Self::Bool),
            8 => Some(Self::String),
            9 => Some(Self::Array),
            10 => Some(Self::U64),
            11 => Some(Self::I64),
            12 => Some(Self::F64),
            _ => None,
        }
    }

    /// Nome do tipo como aparece no formato GGUF.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::U8 => "uint8",
            Self::I8 => "int8",
            Self::U16 => "uint16",
            Self::I16 => "int16",
            Self::U32 => "uint32",
            Self::I32 => "int32",
            Self::F32 => "float32",
            Self::Bool => "bool",
            Self::String => "string",
            Self::Array => "array",
            Self::U64 => "uint64",
            Self::I64 => "int64",
            Self::F64 => "float64",
        }
    }

    /// Tamanho fixo em bytes de um valor escalar, ou `None` para `String`/`Array`.
    #[must_use]
    pub fn fixed_size(self) -> Option<usize> {
        match self {
            Self::U8 | Self::I8 | Self::Bool => Some(1),
            Self::U16 | Self::I16 => Some(2),
            Self::U32 | Self::I32 | Self::F32 => Some(4),
            Self::U64 | Self::I64 | Self::F64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GgufType;

    #[test]
    fn roundtrip_dos_ids_conhecidos() {
        for id in 0..=12 {
            let ty = GgufType::from_u32(id).expect("id válido");
            assert_eq!(ty.fixed_size().is_some(), id != 8 && id != 9);
        }
        assert!(GgufType::from_u32(13).is_none());
    }
}
