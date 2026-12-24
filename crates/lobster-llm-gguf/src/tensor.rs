//! Informações de um tensor descritas no índice do arquivo GGUF.

use crate::ggml_type::GgmlType;

/// Metadados de um tensor declarados no arquivo GGUF.
///
/// O tensor em si não carrega dados: [`offset`](Self::offset) é relativo ao
/// início da seção de dados do arquivo e [`byte_size`](Self::byte_size) é o
/// tamanho calculado a partir das dimensões e do tipo ggml.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    offset: u64,
    element_count: u64,
    byte_size: u64,
}

impl TensorInfo {
    /// Constrói a informação de tensor com valores já validados pelo parser.
    pub(crate) fn new(
        name: String,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        offset: u64,
        element_count: u64,
        byte_size: u64,
    ) -> Self {
        Self {
            name,
            dims,
            ggml_type,
            offset,
            element_count,
            byte_size,
        }
    }

    /// Nome do tensor.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Dimensões do tensor na ordem do arquivo (`ne[0]` primeiro).
    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Tipo ggml dos dados do tensor.
    #[must_use]
    pub fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    /// Offset em bytes relativo ao início da seção de dados.
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Número total de elementos do tensor.
    #[must_use]
    pub fn element_count(&self) -> u64 {
        self.element_count
    }

    /// Tamanho em bytes ocupado pelos dados do tensor.
    #[must_use]
    pub fn byte_size(&self) -> u64 {
        self.byte_size
    }
}
