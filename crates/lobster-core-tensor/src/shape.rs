//! Forma (dimensões) de um tensor em layout contíguo row-major.

use crate::error::TensorError;

/// Dimensões de um tensor, da mais externa para a mais interna.
///
/// Em tensores carregados do GGUF, a ordem precisa ser invertida em relação às
/// dimensões `ne[0..]` do arquivo: o GGUF lista a dimensão mais contígua primeiro.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    /// Cria uma forma a partir das dimensões informadas.
    #[must_use]
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self { dims: dims.into() }
    }

    /// Retorna as dimensões da forma.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Quantidade de dimensões (rank) do tensor.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Produto das dimensões, verificando overflow.
    ///
    /// Um tensor escalar (forma vazia) tem um elemento.
    ///
    /// # Errors
    ///
    /// Retorna [`TensorError::ElementCountOverflow`] se o produto estourar `usize`.
    pub fn element_count(&self) -> Result<usize, TensorError> {
        let mut count: usize = 1;
        for &dim in &self.dims {
            count = count
                .checked_mul(dim)
                .ok_or_else(|| TensorError::ElementCountOverflow {
                    dims: self.dims.clone(),
                })?;
        }
        Ok(count)
    }

    /// Verifica se a forma tem exatamente as dimensões esperadas.
    #[must_use]
    pub fn matches(&self, expected: &[usize]) -> bool {
        self.dims == expected
    }
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Self::new(dims)
    }
}

impl From<&[usize]> for Shape {
    fn from(dims: &[usize]) -> Self {
        Self::new(dims.to_vec())
    }
}
