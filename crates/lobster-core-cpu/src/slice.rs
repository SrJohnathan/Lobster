//! Leitores e escritores tipados sobre tensores F32/F16.
//!
//! Evitam repetir o despacho de tipo dentro dos laços dos kernels. As formas já
//! foram validadas antes da chamada, então os índices estão sempre no limite.

use lobster_core_tensor::{DType, F16, Tensor};

/// Visão somente leitura dos elementos de um tensor, sempre convertidos para `f32`.
pub(crate) enum Slice<'a> {
    F32(&'a [f32]),
    F16(&'a [F16]),
}

impl<'a> Slice<'a> {
    /// Cria uma visão do tensor; o tensor sempre armazena F32 ou F16.
    pub(crate) fn new(tensor: &'a Tensor) -> Self {
        match (tensor.as_f32(), tensor.as_f16()) {
            (Some(data), None) => Self::F32(data),
            (None, Some(data)) => Self::F16(data),
            _ => unreachable!("tensor sempre armazena F32 ou F16"),
        }
    }

    /// Quantidade de elementos visíveis.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::F32(data) => data.len(),
            Self::F16(data) => data.len(),
        }
    }

    /// Lê um elemento convertido para `f32`.
    pub(crate) fn get(&self, index: usize) -> f32 {
        match self {
            Self::F32(data) => data[index],
            Self::F16(data) => data[index].to_f32(),
        }
    }
}

/// Visão mutável dos elementos de um tensor, convertendo valores `f32` na escrita.
pub(crate) enum SliceMut<'a> {
    F32(&'a mut [f32]),
    F16(&'a mut [F16]),
}

impl<'a> SliceMut<'a> {
    /// Cria uma visão mutável do tensor; o tensor sempre armazena F32 ou F16.
    pub(crate) fn new(tensor: &'a mut Tensor) -> Self {
        if tensor.dtype() == DType::F32 {
            match tensor.as_f32_mut() {
                Some(data) => Self::F32(data),
                None => unreachable!("tensor F32 sempre tem dados F32"),
            }
        } else {
            match tensor.as_f16_mut() {
                Some(data) => Self::F16(data),
                None => unreachable!("tensor F16 sempre tem dados F16"),
            }
        }
    }

    /// Lê um elemento convertido para `f32`.
    pub(crate) fn get(&self, index: usize) -> f32 {
        match self {
            Self::F32(data) => data[index],
            Self::F16(data) => data[index].to_f32(),
        }
    }

    /// Escreve um elemento, convertendo para o tipo do tensor.
    pub(crate) fn set(&mut self, index: usize, value: f32) {
        match self {
            Self::F32(data) => data[index] = value,
            Self::F16(data) => data[index] = F16::from_f32(value),
        }
    }
}
