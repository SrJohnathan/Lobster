//! Workspace reutilizável do passo de decodificação do Gemma 4.
//!
//! Evita alocar `Tensor` e `Vec` a cada chamada linear: os tensores de entrada
//! e saída ficam em cache por comprimento e os buffers intermediários (norma,
//! projeções, ativações e seno/cosseno do RoPE) são reaproveitados entre
//! tokens e camadas.

use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

/// Tensores de entrada e saída reutilizados por comprimento.
#[derive(Default)]
pub(crate) struct LinearWorkspace {
    inputs: Vec<(usize, Tensor)>,
    outputs: Vec<(usize, Tensor)>,
}

impl LinearWorkspace {
    // Devolve os tensores de entrada (`colunas`) e saída (`linhas`), criando-os
    // apenas na primeira vez que cada comprimento aparece.
    pub(crate) fn pair(
        &mut self,
        cols: usize,
        rows: usize,
    ) -> Result<(&mut Tensor, &mut Tensor), ModelError> {
        let input = tensor_for(&mut self.inputs, cols)?;
        let output = tensor_for(&mut self.outputs, rows)?;
        Ok((input, output))
    }
}

// Busca ou cria um tensor `[len]` em F32 na lista.
fn tensor_for(list: &mut Vec<(usize, Tensor)>, len: usize) -> Result<&mut Tensor, ModelError> {
    if let Some(position) = list.iter().position(|(size, _)| *size == len) {
        return Ok(&mut list[position].1);
    }
    let tensor = Tensor::zeros_f32(Shape::new(vec![len]))?;
    list.push((len, tensor));
    Ok(&mut list.last_mut().expect("tensor recém-inserido").1)
}

/// Buffers reaproveitados entre tokens do Gemma 4.
#[derive(Default)]
pub(crate) struct TokenScratch {
    pub(crate) linear: LinearWorkspace,
    pub(crate) x: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn: Vec<f32>,
    pub(crate) projected: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) activated: Vec<f32>,
    pub(crate) ple: Vec<f32>,
    pub(crate) gate_ple: Vec<f32>,
    pub(crate) gated: Vec<f32>,
    pub(crate) sin_local: Vec<f32>,
    pub(crate) cos_local: Vec<f32>,
    pub(crate) sin_global: Vec<f32>,
    pub(crate) cos_global: Vec<f32>,
}
