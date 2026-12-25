//! Operações de referência específicas do Gemma 4.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

use super::cache::Entry;
use super::profile;

// Usa o backend para produtos lineares, mantendo pesos quantizados em blocos.
pub(super) fn linear(
    backend: &dyn Backend,
    weight: &Tensor,
    input: &[f32],
) -> Result<Vec<f32>, ModelError> {
    profile::linear(|| {
        let dims = weight.shape().dims();
        if dims.len() != 2 || dims[1] != input.len() {
            return Err(ModelError::InvalidConfig(
                "produto linear Gemma 4 incompatível",
            ));
        }
        let input = Tensor::from_f32(Shape::new(vec![input.len()]), input.to_vec())?;
        let mut output = Tensor::zeros_f32(Shape::new(vec![dims[0]]))?;
        backend.mat_vec(weight, &input, &mut output)?;
        Ok(output.to_f32())
    })
}

// RMSNorm é aplicado separadamente a cada cabeça ou segmento PLE.
pub(super) fn rms(input: &mut [f32], weight: Option<&[f32]>, epsilon: f32) {
    profile::rms(|| {
        let mean = input.iter().map(|v| v * v).sum::<f32>() / input.len() as f32;
        let scale = (mean + epsilon).sqrt().recip();
        for (i, value) in input.iter_mut().enumerate() {
            *value *= scale * weight.map_or(1.0, |w| w[i]);
        }
    });
}

// Gemma usa pares NeoX e fatores de frequência opcionais na atenção global.
pub(super) fn rope(
    values: &mut [f32],
    dim: usize,
    position: usize,
    theta: f32,
    factors: Option<&[f32]>,
) {
    profile::rope(|| {
        for head in values.chunks_exact_mut(dim) {
            for i in 0..dim / 2 {
                let factor = factors.map_or(1.0, |f| f[i]);
                let angle = position as f32 * theta.powf(-2.0 * i as f32 / dim as f32) / factor;
                let (sin, cos) = angle.sin_cos();
                let a = head[i];
                let b = head[i + dim / 2];
                head[i] = a * cos - b * sin;
                head[i + dim / 2] = a * sin + b * cos;
            }
        }
    });
}

// Atenção GQA causal com escala 1 e janela opcional, incluindo o token atual.
pub(super) fn attention(
    query: &[f32],
    entries: &[Entry],
    heads: usize,
    kv_heads: usize,
    dim: usize,
    window: Option<usize>,
) -> Vec<f32> {
    profile::attention(|| attention_inner(query, entries, heads, kv_heads, dim, window))
}

// Corpo da atenção causal, separado para ser medido pelo perfil.
fn attention_inner(
    query: &[f32],
    entries: &[Entry],
    heads: usize,
    kv_heads: usize,
    dim: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let start = window.map_or(0, |n| entries.len().saturating_sub(n));
    let entries = &entries[start..];
    let mut out = vec![0.0; heads * dim];
    let mut scores = vec![0.0; entries.len()];
    for head in 0..heads {
        let q = &query[head * dim..(head + 1) * dim];
        let kv = head / (heads / kv_heads) * dim;
        for (score, entry) in scores.iter_mut().zip(entries) {
            *score = q
                .iter()
                .zip(&entry.keys[kv..kv + dim])
                .map(|(a, b)| a * b)
                .sum();
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for score in &mut scores {
            *score = (*score - max).exp();
            sum += *score;
        }
        let dest = &mut out[head * dim..(head + 1) * dim];
        for (score, entry) in scores.iter().zip(entries) {
            for (value, v) in dest.iter_mut().zip(&entry.values[kv..kv + dim]) {
                *value += score / sum * v;
            }
        }
    }
    out
}

// Aproximação tanh de GELU usada por ggml.
pub(super) fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_attention_excludes_old_tokens_and_groups_heads() {
        let entries = [
            Entry {
                keys: vec![0.0, 0.0],
                values: vec![1.0, 2.0],
            },
            Entry {
                keys: vec![0.0, 0.0],
                values: vec![3.0, 4.0],
            },
        ];
        let query = [1.0, 0.0, 0.0, 1.0];
        assert_eq!(
            attention(&query, &entries, 2, 1, 2, Some(1)),
            [3.0, 4.0, 3.0, 4.0]
        );
        assert_eq!(
            attention(&query, &entries, 2, 1, 2, None),
            [2.0, 3.0, 2.0, 3.0]
        );
    }

    #[test]
    fn rope_preserves_norm_and_uses_factors() {
        let mut a = [1.0, 2.0, 3.0, 4.0];
        let mut b = a;
        rope(&mut a, 4, 2, 10_000.0, None);
        rope(&mut b, 4, 2, 10_000.0, Some(&[2.0, 2.0]));
        assert_ne!(a, b);
        assert!((a.iter().map(|x| x * x).sum::<f32>() - 30.0).abs() < 1e-4);
    }
}
