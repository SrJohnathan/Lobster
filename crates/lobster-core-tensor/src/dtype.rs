//! Tipos de armazenamento suportados pelos tensores do Core.

use lobster_core_quant::{iq4_nl, iq4_xs, q4_0, q4_k, q5_k, q6_k, q8_0};

/// Tipo de armazenamento de um tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum DType {
    /// Ponto flutuante IEEE 754 de 32 bits.
    F32,
    /// Ponto flutuante IEEE 754 de 16 bits (meia precisão).
    F16,
    /// Blocos Q8_0 (32 valores em 34 bytes).
    Q8_0,
    /// Blocos Q4_0 (32 valores em 18 bytes).
    Q4_0,
    /// Blocos Q4_K (256 valores em 144 bytes).
    Q4_K,
    /// Blocos Q5_K (256 valores em 176 bytes).
    Q5_K,
    /// Blocos Q6_K (256 valores em 210 bytes).
    Q6_K,
    /// Blocos IQ4_NL (32 valores em 18 bytes, tabela não linear).
    IQ4_NL,
    /// Blocos IQ4_XS (256 valores em 136 bytes, escalas de 6 bits).
    IQ4_XS,
}

impl DType {
    /// Indica se o tipo armazena blocos quantizados.
    #[must_use]
    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16)
    }

    /// Quantidade de valores lógicos representados por bloco.
    ///
    /// Tipos densos têm um valor por "bloco" (o próprio elemento).
    #[must_use]
    pub const fn block_values(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q8_0 => q8_0::BLOCK_VALUES,
            Self::Q4_0 => q4_0::BLOCK_VALUES,
            Self::Q4_K => q4_k::BLOCK_VALUES,
            Self::Q5_K => q5_k::BLOCK_VALUES,
            Self::Q6_K => q6_k::BLOCK_VALUES,
            Self::IQ4_NL => iq4_nl::BLOCK_VALUES,
            Self::IQ4_XS => iq4_xs::BLOCK_VALUES,
        }
    }

    /// Bytes ocupados por bloco (ou por elemento, nos tipos densos).
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q8_0 => q8_0::BLOCK_BYTES,
            Self::Q4_0 => q4_0::BLOCK_BYTES,
            Self::Q4_K => q4_k::BLOCK_BYTES,
            Self::Q5_K => q5_k::BLOCK_BYTES,
            Self::Q6_K => q6_k::BLOCK_BYTES,
            Self::IQ4_NL => iq4_nl::BLOCK_BYTES,
            Self::IQ4_XS => iq4_xs::BLOCK_BYTES,
        }
    }

    /// Nome curto do tipo, usado em mensagens de erro.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0 => "Q4_0",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ4_XS => "IQ4_XS",
        }
    }
}
