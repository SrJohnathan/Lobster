//! Workspace reutilizável do passo de decodificação do Gemma 4.
//!
//! Evita alocar `Tensor` e `Vec` a cada chamada linear: os tensores de entrada
//! e saída ficam em cache por comprimento e os buffers intermediários (norma,
//! projeções, ativações e seno/cosseno do RoPE) são reaproveitados entre
//! tokens e camadas.

use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

/// Tensores de entrada e saída reutilizados por comprimento.
///
/// `out0..out2` são pools de saída independentes para permitir que uma
/// chamada agrupada (`mat_vec_group`) mantenha vários tensores de saída
/// emprestados ao mesmo tempo, mesmo quando todos têm o mesmo comprimento.
#[derive(Default)]
pub(crate) struct LinearWorkspace {
    inputs: Vec<(usize, Tensor)>,
    out0: Vec<(usize, Tensor)>,
    out1: Vec<(usize, Tensor)>,
    out2: Vec<(usize, Tensor)>,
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
        let output = tensor_for(&mut self.out0, rows)?;
        Ok((input, output))
    }

    /// Devolve a entrada e duas saídas independentes para projeções agrupadas.
    ///
    /// Entradas relevantes: `cols` e os comprimentos `rows_a` e `rows_b`.
    /// Erros: alocação inválida ou incompatível com o formato F32.
    pub(crate) fn pair2(
        &mut self,
        cols: usize,
        rows_a: usize,
        rows_b: usize,
    ) -> Result<(&mut Tensor, &mut Tensor, &mut Tensor), ModelError> {
        let input = tensor_for(&mut self.inputs, cols)?;
        let out_a = tensor_for(&mut self.out0, rows_a)?;
        let out_b = tensor_for(&mut self.out1, rows_b)?;
        Ok((input, out_a, out_b))
    }

    /// Devolve a entrada e três saídas independentes para projeções agrupadas.
    ///
    /// Entradas relevantes: `cols` e os comprimentos das três saídas.
    /// Erros: alocação inválida ou incompatível com o formato F32.
    pub(crate) fn pair3(
        &mut self,
        cols: usize,
        rows_a: usize,
        rows_b: usize,
        rows_c: usize,
    ) -> Result<(&mut Tensor, &mut Tensor, &mut Tensor, &mut Tensor), ModelError> {
        let input = tensor_for(&mut self.inputs, cols)?;
        let out_a = tensor_for(&mut self.out0, rows_a)?;
        let out_b = tensor_for(&mut self.out1, rows_b)?;
        let out_c = tensor_for(&mut self.out2, rows_c)?;
        Ok((input, out_a, out_b, out_c))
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
