//! Tipos escalares suportados pelos tensores do Core.

/// Tipo de armazenamento de um tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// Ponto flutuante IEEE 754 de 32 bits.
    F32,
    /// Ponto flutuante IEEE 754 de 16 bits (meia precisão).
    F16,
}

impl DType {
    /// Tamanho em bytes de um elemento deste tipo.
    #[must_use]
    pub const fn size_in_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// Nome curto do tipo, usado em mensagens de erro.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
        }
    }
}
