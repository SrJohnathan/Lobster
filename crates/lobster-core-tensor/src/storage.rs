//! Armazenamento interno de tensores e fonte compartilhada de bytes.

use std::fmt;
use std::sync::Arc;

use crate::DType;
use crate::F16;

/// Fonte compartilhada de bytes imutáveis (por exemplo, um arquivo em mmap).
pub type SharedBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// Dados quantizados: bytes próprios ou uma fatia compartilhada de uma fonte.
#[derive(Clone)]
pub(crate) enum QuantizedData {
    Owned(Vec<u8>),
    Shared {
        source: SharedBytes,
        offset: usize,
        len: usize,
    },
}

impl QuantizedData {
    /// Fatia mutável dos bytes próprios; fontes compartilhadas são imutáveis.
    pub(crate) fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Owned(data) => Some(data),
            Self::Shared { .. } => None,
        }
    }

    /// Fatia efetiva de bytes de blocos.
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(data) => data,
            Self::Shared {
                source,
                offset,
                len,
            } => {
                let bytes: &[u8] = source.as_ref().as_ref();
                &bytes[*offset..*offset + *len]
            }
        }
    }
}

impl fmt::Debug for QuantizedData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Owned(data) => f.debug_struct("Owned").field("len", &data.len()).finish(),
            Self::Shared { offset, len, .. } => f
                .debug_struct("Shared")
                .field("offset", offset)
                .field("len", len)
                .finish(),
        }
    }
}

impl PartialEq for QuantizedData {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// Dados armazenados em um tensor.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Storage {
    F32(Vec<f32>),
    F16(Vec<F16>),
    /// Bytes de blocos quantizados; a variante só é criada com tipo quantizado.
    Quantized {
        dtype: DType,
        data: QuantizedData,
    },
}
