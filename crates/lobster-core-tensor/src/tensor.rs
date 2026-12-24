//! Tensor contíguo em layout row-major com armazenamento F32 ou F16.

use crate::DType;
use crate::F16;
use crate::error::TensorError;
use crate::shape::Shape;

/// Dados armazenados em um tensor.
#[derive(Debug, Clone, PartialEq)]
enum Storage {
    F32(Vec<f32>),
    F16(Vec<F16>),
    /// Bytes de blocos quantizados; a variante só é criada com tipo quantizado.
    Quantized {
        dtype: DType,
        data: Vec<u8>,
    },
}

/// Tensor denso e contíguo, em layout row-major (última dimensão mais interna).
///
/// A forma é validada na criação: a quantidade de elementos precisa ser o
/// produto das dimensões, sem overflow. Views e strides não são representados
/// neste estágio; operações que precisam de recortes usam índices explícitos.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Shape,
    storage: Storage,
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
            storage: Storage::Quantized { dtype, data },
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
                data.len() / dtype.block_bytes() * dtype.block_values()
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
            Storage::Quantized { data, .. } => Some(data),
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
                crate::quant::dequantize_to(*dtype, data, &mut output);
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
                crate::quant::get_f32(*dtype, data, index)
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
