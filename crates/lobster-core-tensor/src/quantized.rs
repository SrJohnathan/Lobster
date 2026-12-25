//! Construção de tensores quantizados (bytes próprios ou compartilhados).

use crate::DType;
use crate::SharedBytes;
use crate::error::TensorError;
use crate::shape::Shape;
use crate::storage::{QuantizedData, Storage};
use crate::tensor::{Tensor, next_id};

impl Tensor {
    /// Cria um tensor quantizado a partir dos bytes de blocos.
    ///
    /// `dtype` precisa ser um formato quantizado (`Q8_0`, `Q4_0`, `Q4_K` ou
    /// `Q6_K`); a quantidade de elementos da forma precisa ser múltipla dos
    /// valores por bloco e `data` precisa ter exatamente os bytes desses blocos.
    ///
    /// # Errors
    ///
    /// Retorna erro se `dtype` não for quantizado, se a forma não for
    /// compatível com o bloco ou se a quantidade de bytes não corresponder.
    pub fn from_quantized(dtype: DType, shape: Shape, data: Vec<u8>) -> Result<Self, TensorError> {
        if !dtype.is_quantized() {
            return Err(TensorError::NotQuantized { dtype });
        }
        let elements = shape.element_count()?;
        let block_values = dtype.block_values();
        if elements % block_values != 0 {
            return Err(TensorError::QuantizedElementCount {
                dtype,
                elements,
                block_values,
            });
        }
        let expected = (elements / block_values)
            .checked_mul(dtype.block_bytes())
            .ok_or_else(|| TensorError::ElementCountOverflow {
                dims: shape.dims().to_vec(),
            })?;
        if data.len() != expected {
            return Err(TensorError::QuantizedByteLength {
                dtype,
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            shape,
            storage: Storage::Quantized {
                dtype,
                data: QuantizedData::Owned(data),
            },
            id: next_id(),
        })
    }

    /// Cria um tensor quantizado compartilhando uma faixa de bytes de `source`.
    ///
    /// `offset` e `len` delimitam os bytes dos blocos dentro de `source`; nada
    /// é copiado. A fonte é mantida viva pelo tensor via [`SharedBytes`].
    ///
    /// # Errors
    ///
    /// Retorna erro se `dtype` não for quantizado, se a forma não for
    /// compatível com o bloco, se `len` diferir do esperado ou se a faixa
    /// exceder o tamanho de `source`.
    pub fn from_quantized_shared(
        dtype: DType,
        shape: Shape,
        source: SharedBytes,
        offset: usize,
        len: usize,
    ) -> Result<Self, TensorError> {
        if !dtype.is_quantized() {
            return Err(TensorError::NotQuantized { dtype });
        }
        let elements = shape.element_count()?;
        let block_values = dtype.block_values();
        if elements % block_values != 0 {
            return Err(TensorError::QuantizedElementCount {
                dtype,
                elements,
                block_values,
            });
        }
        let expected = (elements / block_values)
            .checked_mul(dtype.block_bytes())
            .ok_or_else(|| TensorError::ElementCountOverflow {
                dims: shape.dims().to_vec(),
            })?;
        if len != expected {
            return Err(TensorError::QuantizedByteLength {
                dtype,
                expected,
                actual: len,
            });
        }
        let total = source.as_ref().as_ref().len();
        let Some(end) = offset.checked_add(len) else {
            return Err(TensorError::SharedRangeOutOfBounds { offset, len, total });
        };
        if end > total {
            return Err(TensorError::SharedRangeOutOfBounds { offset, len, total });
        }
        Ok(Self {
            shape,
            storage: Storage::Quantized {
                dtype,
                data: QuantizedData::Shared {
                    source,
                    offset,
                    len,
                },
            },
            id: next_id(),
        })
    }
}
