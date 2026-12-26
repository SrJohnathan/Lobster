//! Buffers reutilizáveis do prefill em lote do Gemma 4.
//!
//! Cada papel (norma, Q, atenção, gate, ...) mantém um tensor próprio, que só
//! é realocado quando a forma muda entre camadas. Isso elimina as alocações e
//! cópias por produto linear do caminho antigo.

use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

/// Tensor de rascunho com forma `[linhas, colunas]` reutilizado pelo lote.
pub(super) struct ScratchTensor {
    tensor: Option<Tensor>,
}

impl ScratchTensor {
    /// Cria o rascunho ainda sem tensor alocado.
    pub(super) const fn new() -> Self {
        Self { tensor: None }
    }

    /// Devolve o tensor com a forma pedida, realocando apenas se necessário.
    ///
    /// O conteúdo anterior não é preservado; os chamadores sobrescrevem todos
    /// os elementos antes de ler. Retorna erro de alocação/tipo F32.
    pub(super) fn get(&mut self, rows: usize, cols: usize) -> Result<&mut Tensor, ModelError> {
        let matches = self
            .tensor
            .as_ref()
            .is_some_and(|tensor| tensor.shape().dims() == [rows, cols]);
        if !matches {
            self.tensor = Some(Tensor::zeros_f32(Shape::new(vec![rows, cols]))?);
        }
        self.tensor
            .as_mut()
            .ok_or(ModelError::InvalidConfig("rascunho de lote indisponível"))
    }

    /// Devolve a visão F32 mutável com a forma pedida.
    pub(super) fn get_f32_mut(
        &mut self,
        rows: usize,
        cols: usize,
    ) -> Result<&mut [f32], ModelError> {
        self.get(rows, cols)?
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("rascunho de lote deve ser F32"))
    }

    /// Devolve a visão F32 imutável com a forma pedida.
    pub(super) fn get_f32(&mut self, rows: usize, cols: usize) -> Result<&[f32], ModelError> {
        self.get(rows, cols)?
            .as_f32()
            .ok_or(ModelError::InvalidConfig("rascunho de lote deve ser F32"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rascunho_reutiliza_e_realoca_quando_a_forma_muda() {
        let mut scratch = ScratchTensor::new();
        let first = scratch.get_f32_mut(2, 3).expect("aloca");
        first.copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(
            scratch.get_f32(2, 3).expect("lê"),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        let resized = scratch.get_f32_mut(1, 4).expect("realoca");
        assert_eq!(resized.len(), 4);
        assert_eq!(scratch.get_f32(1, 4).expect("lê").len(), 4);
    }
}
