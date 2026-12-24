//! Tensor contíguo em layout row-major com armazenamento F32, F16 ou quantizado.

use std::fmt;

use crate::DType;
use crate::F16;
use crate::error::TensorError;
use crate::shape::Shape;
use crate::storage::Storage;

/// Tensor denso e contíguo, em layout row-major (última dimensão mais interna).
///
/// A forma é validada na criação: a quantidade de elementos precisa ser o
/// produto das dimensões, sem overflow. Views e strides não são representados
/// neste estágio; operações que precisam de recortes usam índices explícitos.
/// Tensores quantizados podem compartilhar bytes de uma fonte externa (como o
/// mmap do GGUF) sem copiá-los.
#[derive(Clone)]
pub struct Tensor {
    pub(crate) shape: Shape,
    pub(crate) storage: Storage,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype())
            .finish_non_exhaustive()
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.storage == other.storage
    }
}

impl Tensor {
    /// Cria um tensor F32 a partir da forma e dos dados.
    ///
    /// # Errors
    ///
    /// Retorna erro se o produto das dimensões estourar ou se a quantidade de
    /// dados não corresponder à forma.
    pub fn from_f32(shape: Shape, data: Vec<f32>) -> Result<Self, TensorError> {
        validate_len(&shape, data.len())?;
        Ok(Self {
            shape,
            storage: Storage::F32(data),
        })
    }

    /// Cria um tensor F16 a partir da forma e dos dados.
    ///
    /// # Errors
    ///
    /// Retorna erro se o produto das dimensões estourar ou se a quantidade de
    /// dados não corresponder à forma.
    pub fn from_f16(shape: Shape, data: Vec<F16>) -> Result<Self, TensorError> {
        validate_len(&shape, data.len())?;
        Ok(Self {
            shape,
            storage: Storage::F16(data),
        })
    }

    /// Cria um tensor F32 preenchido com zeros.
    ///
    /// # Errors
    ///
    /// Retorna erro se o produto das dimensões estourar ou se a alocação falhar.
    pub fn zeros_f32(shape: Shape) -> Result<Self, TensorError> {
        let count = shape.element_count()?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|_| TensorError::AllocationFailed { elements: count })?;
        data.resize(count, 0.0);
        Ok(Self {
            shape,
            storage: Storage::F32(data),
        })
    }

    /// Cria um tensor F16 preenchido com zeros.
    ///
    /// # Errors
    ///
    /// Retorna erro se o produto das dimensões estourar ou se a alocação falhar.
    pub fn zeros_f16(shape: Shape) -> Result<Self, TensorError> {
        let count = shape.element_count()?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|_| TensorError::AllocationFailed { elements: count })?;
        data.resize(count, F16::ZERO);
        Ok(Self {
            shape,
            storage: Storage::F16(data),
        })
    }

    /// Forma do tensor.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Tipo de armazenamento do tensor.
    #[must_use]
    pub fn dtype(&self) -> DType {
        match &self.storage {
            Storage::F32(_) => DType::F32,
            Storage::F16(_) => DType::F16,
            Storage::Quantized { dtype, .. } => *dtype,
        }
    }

    /// Quantidade de elementos lógicos do tensor.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.storage {
            Storage::F32(data) => data.len(),
            Storage::F16(data) => data.len(),
            Storage::Quantized { dtype, data } => {
                data.as_slice().len() / dtype.block_bytes() * dtype.block_values()
            }
        }
    }

    /// Indica se o tensor não tem elementos.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Acesso aos dados como `f32`, quando o tensor é F32.
    #[must_use]
    pub fn as_f32(&self) -> Option<&[f32]> {
        match &self.storage {
            Storage::F32(data) => Some(data),
            Storage::F16(_) | Storage::Quantized { .. } => None,
        }
    }

    /// Acesso mutável aos dados como `f32`, quando o tensor é F32.
    #[must_use]
    pub fn as_f32_mut(&mut self) -> Option<&mut [f32]> {
        match &mut self.storage {
            Storage::F32(data) => Some(data),
            Storage::F16(_) | Storage::Quantized { .. } => None,
        }
    }

    /// Acesso aos dados como `F16`, quando o tensor é F16.
    #[must_use]
    pub fn as_f16(&self) -> Option<&[F16]> {
        match &self.storage {
            Storage::F16(data) => Some(data),
            Storage::F32(_) | Storage::Quantized { .. } => None,
        }
    }

    /// Acesso mutável aos dados como `F16`, quando o tensor é F16.
    #[must_use]
    pub fn as_f16_mut(&mut self) -> Option<&mut [F16]> {
        match &mut self.storage {
            Storage::F16(data) => Some(data),
            Storage::F32(_) | Storage::Quantized { .. } => None,
        }
    }

    /// Acesso aos bytes de blocos, quando o tensor é quantizado.
    #[must_use]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match &self.storage {
            Storage::Quantized { data, .. } => Some(data.as_slice()),
            Storage::F32(_) | Storage::F16(_) => None,
        }
    }

    /// Copia os elementos convertidos para `f32`.
    ///
    /// Usado por caminhos de referência e testes; tensores F32 são copiados
    /// diretamente, F16 são convertidos elemento a elemento e tensores
    /// quantizados são dequantizados bloco a bloco.
    #[must_use]
    pub fn to_f32(&self) -> Vec<f32> {
        match &self.storage {
            Storage::F32(data) => data.clone(),
            Storage::F16(data) => data.iter().map(|value| value.to_f32()).collect(),
            Storage::Quantized { dtype, data } => {
                let mut output = vec![0.0f32; self.len()];
                crate::quant::dequantize_to(*dtype, data.as_slice(), &mut output);
                output
            }
        }
    }

    /// Muda a forma sem mover os dados, exigindo a mesma quantidade de elementos.
    ///
    /// Útil para alternar entre a visão 1D (usada por `mat_vec`) e a visão 2D
    /// `[n_heads, head_dim]` (usada por RoPE e atenção) sem cópia.
    ///
    /// # Errors
    ///
    /// Retorna erro se o produto das dimensões estourar ou se a quantidade de
    /// elementos não corresponder ao tensor atual.
    pub fn reshape(&mut self, shape: Shape) -> Result<(), TensorError> {
        let expected = shape.element_count()?;
        let actual = self.len();
        if expected != actual {
            return Err(TensorError::DataLengthMismatch { expected, actual });
        }
        self.shape = shape;
        Ok(())
    }

    /// Retorna um elemento como `f32`, convertendo F16 ou dequantizando o bloco.
    #[must_use]
    pub fn get_f32(&self, index: usize) -> Option<f32> {
        match &self.storage {
            Storage::F32(data) => data.get(index).copied(),
            Storage::F16(data) => data.get(index).map(|value| value.to_f32()),
            Storage::Quantized { dtype, data } => {
                if index >= self.len() {
                    return None;
                }
                crate::quant::get_f32(*dtype, data.as_slice(), index)
            }
        }
    }
}

/// Verifica se a quantidade de dados corresponde ao produto das dimensões.
fn validate_len(shape: &Shape, actual: usize) -> Result<(), TensorError> {
    let expected = shape.element_count()?;
    if expected != actual {
        return Err(TensorError::DataLengthMismatch { expected, actual });
    }
    Ok(())
}
