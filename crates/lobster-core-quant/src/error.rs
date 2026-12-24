//! Erros das rotinas de quantização e dequantização.

use std::fmt;

/// Erros retornados pelas rotinas de quantização e dequantização.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    /// O buffer de bytes não tem tamanho múltiplo do bloco do formato.
    InvalidByteLength {
        /// Nome do formato (por exemplo, `"Q4_K"`).
        format: &'static str,
        /// Bytes por bloco do formato.
        block_bytes: usize,
        /// Tamanho recebido.
        actual: usize,
    },
    /// O buffer de valores não tem quantidade múltipla de valores por bloco.
    InvalidValueLength {
        /// Nome do formato.
        format: &'static str,
        /// Valores por bloco do formato.
        block_values: usize,
        /// Quantidade recebida.
        actual: usize,
    },
    /// A saída de dequantização não tem a quantidade exata de valores.
    ValueCountMismatch {
        /// Nome do formato.
        format: &'static str,
        /// Valores esperados.
        expected: usize,
        /// Valores fornecidos.
        actual: usize,
    },
    /// A saída de quantização não tem a quantidade exata de bytes.
    ByteCountMismatch {
        /// Nome do formato.
        format: &'static str,
        /// Bytes esperados.
        expected: usize,
        /// Bytes fornecidos.
        actual: usize,
    },
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidByteLength {
                format,
                block_bytes,
                actual,
            } => write!(
                f,
                "{format}: {actual} bytes não são múltiplos do bloco de {block_bytes} bytes"
            ),
            Self::InvalidValueLength {
                format,
                block_values,
                actual,
            } => write!(
                f,
                "{format}: {actual} valores não são múltiplos do bloco de {block_values} valores"
            ),
            Self::ValueCountMismatch {
                format,
                expected,
                actual,
            } => write!(
                f,
                "{format}: saída com {actual} valores, esperados {expected}"
            ),
            Self::ByteCountMismatch {
                format,
                expected,
                actual,
            } => write!(
                f,
                "{format}: saída com {actual} bytes, esperados {expected}"
            ),
        }
    }
}

impl std::error::Error for QuantError {}
