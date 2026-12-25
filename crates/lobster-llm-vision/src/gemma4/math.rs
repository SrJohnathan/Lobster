//! Operações de referência do ViT Gemma 4.

use lobster_core_tensor::{Shape, Tensor};

use crate::VisionError;

use super::Config;

// RMSNorm independente para cada linha.
pub(super) fn rms(row: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    let scale = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + eps)
        .sqrt()
        .recip();
    for (i, v) in row.iter_mut().enumerate() {
        *v *= scale * weight.map_or(1.0, |w| w[i]);
    }
}

// Normaliza todas as linhas usando o mesmo vetor de pesos.
pub(super) fn normalize(input: &Tensor, weight: &[f32], eps: f32) -> Result<Tensor, VisionError> {
    let mut out = input.clone();
    let values = out
        .as_f32_mut()
        .ok_or_else(|| VisionError::Invalid("ativação visual deve ser F32".into()))?;
    for row in values.chunks_exact_mut(weight.len()) {
        rms(row, Some(weight), eps);
    }
    Ok(out)
}

// Q/K recebem RMSNorm por cabeça e RoPE bidimensional. V recebe RMSNorm sem peso.
pub(super) fn prepare_qkv(
    input: &mut Tensor,
    weight: Option<&[f32]>,
    cfg: &Config,
    gx: usize,
) -> Result<(), VisionError> {
    let dim = cfg.width / cfg.heads;
    let values = input
        .as_f32_mut()
        .ok_or_else(|| VisionError::Invalid("QKV deve ser F32".into()))?;
    for (token, row) in values.chunks_exact_mut(cfg.width).enumerate() {
        for head in row.chunks_exact_mut(dim) {
            rms(head, weight, cfg.eps);
            if weight.is_some() {
                for (axis, part) in head.chunks_exact_mut(dim / 2).enumerate() {
                    let position = if axis == 0 { token % gx } else { token / gx };
                    let half = part.len() / 2;
                    for i in 0..half {
                        let angle = position as f32 * 100.0_f32.powf(-(i as f32) / half as f32);
                        let (sin, cos) = angle.sin_cos();
                        let (a, b) = (part[i], part[i + half]);
                        part[i] = a * cos - b * sin;
                        part[i + half] = a * sin + b * cos;
                    }
                }
            }
        }
    }
    Ok(())
}

// Atenção visual bidirecional com escala 1, usando um vetor de scores por cabeça.
pub(super) fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
) -> Result<Tensor, VisionError> {
    let dims = q.shape().dims();
    let (tokens, width) = (dims[0], dims[1]);
    let dim = width / heads;
    let qv = q
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("Q deve ser F32".into()))?;
    let kv = k
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("K deve ser F32".into()))?;
    let vv = v
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("V deve ser F32".into()))?;
    let mut out = vec![0.0; tokens * width];
    let mut scores = vec![0.0_f32; tokens];
    for token in 0..tokens {
        for head in 0..heads {
            let offset = head * dim;
            let query = &qv[token * width + offset..token * width + offset + dim];
            for (score, key) in scores.iter_mut().zip(kv.chunks_exact(width)) {
                *score = query
                    .iter()
                    .zip(&key[offset..offset + dim])
                    .map(|(a, b)| a * b)
                    .sum();
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for score in &mut scores {
                *score = (*score - max).exp();
                sum += *score;
            }
            let dest = &mut out[token * width + offset..token * width + offset + dim];
            for (&score, value) in scores.iter().zip(vv.chunks_exact(width)) {
                for (d, x) in dest.iter_mut().zip(&value[offset..offset + dim]) {
                    *d += score / sum * x;
                }
            }
        }
    }
    Ok(Tensor::from_f32(Shape::new(vec![tokens, width]), out)?)
}

// Soma residuais de mesmo formato.
pub(super) fn add(a: &Tensor, b: &Tensor) -> Result<Tensor, VisionError> {
    let a_values = a
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("residual deve ser F32".into()))?;
    let b_values = b
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("residual deve ser F32".into()))?;
    Ok(Tensor::from_f32(
        a.shape().clone(),
        a_values.iter().zip(b_values).map(|(x, y)| x + y).collect(),
    )?)
}

// GELU aproximada multiplicada pela projeção up.
pub(super) fn gated_gelu(gate: &Tensor, up: &Tensor) -> Result<Tensor, VisionError> {
    let g = gate
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("gate deve ser F32".into()))?;
    let u = up
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("up deve ser F32".into()))?;
    let data = g
        .iter()
        .zip(u)
        .map(|(&x, &y)| 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh()) * y)
        .collect();
    Ok(Tensor::from_f32(gate.shape().clone(), data)?)
}

// Média espacial de blocos merge × merge, seguida de escala sqrt(width).
pub(super) fn pool(
    input: &Tensor,
    gx: usize,
    gy: usize,
    cfg: &Config,
) -> Result<Tensor, VisionError> {
    if gx % cfg.merge != 0 || gy % cfg.merge != 0 {
        return Err(VisionError::Invalid(
            "grade visual não alinhada ao pooling".into(),
        ));
    }
    let values = input
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("pooling exige F32".into()))?;
    let mut out = vec![0.0; gx / cfg.merge * (gy / cfg.merge) * cfg.width];
    let scale = (cfg.width as f32).sqrt() / (cfg.merge * cfg.merge) as f32;
    for y in 0..gy / cfg.merge {
        for x in 0..gx / cfg.merge {
            let dest = (y * (gx / cfg.merge) + x) * cfg.width;
            for dy in 0..cfg.merge {
                for dx in 0..cfg.merge {
                    let src = ((y * cfg.merge + dy) * gx + x * cfg.merge + dx) * cfg.width;
                    for j in 0..cfg.width {
                        out[dest + j] += values[src + j] * scale;
                    }
                }
            }
        }
    }
    Ok(Tensor::from_f32(
        Shape::new(vec![gx / cfg.merge * (gy / cfg.merge), cfg.width]),
        out,
    )?)
}
