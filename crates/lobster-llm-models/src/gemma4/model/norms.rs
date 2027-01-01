//! Tensores 1-D das normas para o plano residente.
//!
//! O caminho de referência guarda as normas como `Vec<f32>`; o plano do
//! dispositivo precisa de tensores persistentes para que o cache de pesos
//! reconheça cada norma pelo `content_id` entre tokens, sem reenviá-las.

use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

/// Tensores das normas de uma camada.
pub(crate) struct LayerNorms {
    pub(crate) attn: Tensor,
    pub(crate) attn_post: Tensor,
    pub(crate) ffn: Tensor,
    pub(crate) ffn_post: Tensor,
    pub(crate) post: Tensor,
    pub(crate) q: Tensor,
    pub(crate) k: Option<Tensor>,
    /// Vetor de uns com `head_dim` para a RMSNorm sem peso aplicada a V.
    pub(crate) v_ones: Tensor,
}

/// Tensores das normas globais e por camada.
pub(crate) struct ModelNorms {
    pub(crate) layers: Vec<LayerNorms>,
    pub(crate) output: Tensor,
    pub(crate) per_norm: Tensor,
}

// Cria um tensor F32 1-D a partir dos valores da norma.
fn vector(values: &[f32]) -> Result<Tensor, ModelError> {
    Ok(Tensor::from_f32(
        Shape::new(vec![values.len()]),
        values.to_vec(),
    )?)
}

impl LayerNorms {
    // Monta os tensores das normas a partir da camada carregada.
    pub(crate) fn new(layer: &super::Layer, head_dim: usize) -> Result<Self, ModelError> {
        Ok(Self {
            attn: vector(&layer.norm)?,
            attn_post: vector(&layer.attention_post)?,
            ffn: vector(&layer.ffn_norm)?,
            ffn_post: vector(&layer.ffn_post)?,
            post: vector(&layer.post_norm)?,
            q: vector(&layer.q_norm)?,
            k: layer.k_norm.as_deref().map(vector).transpose()?,
            v_ones: Tensor::from_f32(Shape::new(vec![head_dim]), vec![1.0; head_dim])?,
        })
    }
}

impl ModelNorms {
    /// Lista os tensores das normas para pré-carga no cache de pesos.
    ///
    /// O plano residente resolve as normas pelo cache pelo `content_id`; sem
    /// pré-carregá-las elas entram como misses durante o decode e ainda
    /// expulsam pesos maiores por falta de orçamento.
    pub(crate) fn all_tensors(&self) -> Vec<&Tensor> {
        let mut tensors = Vec::with_capacity(self.layers.len() * 8 + 2);
        tensors.push(&self.output);
        tensors.push(&self.per_norm);
        for layer in &self.layers {
            tensors.extend([
                &layer.attn,
                &layer.attn_post,
                &layer.ffn,
                &layer.ffn_post,
                &layer.post,
                &layer.q,
                &layer.v_ones,
            ]);
            if let Some(k) = &layer.k {
                tensors.push(k);
            }
        }
        tensors
    }

    // Monta todas as normas do modelo na mesma ordem das camadas.
    pub(crate) fn new(
        layers: &[super::Layer],
        head_dims: &[usize],
        output_norm: &[f32],
        per_norm: &[f32],
    ) -> Result<Self, ModelError> {
        let mut norms = Vec::with_capacity(layers.len());
        for (layer, &head_dim) in layers.iter().zip(head_dims) {
            norms.push(LayerNorms::new(layer, head_dim)?);
        }
        Ok(Self {
            layers: norms,
            output: vector(output_norm)?,
            per_norm: vector(per_norm)?,
        })
    }
}
