//! Operações escalares de referência compartilhadas pelo Qwen4.

/// RMSNorm de um fluxo: `out[i] = input[i] * weight[i] / sqrt(mean(x^2) + eps)`.
///
/// `input`, `weight` e `out` têm o mesmo comprimento; a média dos quadrados é
/// calculada em `f32` na ordem linear, como na referência escalar.
pub(super) fn rms_norm_into(input: &[f32], weight: &[f32], epsilon: f32, out: &mut [f32]) {
    let mean = input.iter().map(|v| v * v).sum::<f32>() / input.len() as f32;
    let scale = (mean + epsilon).sqrt().recip();
    for ((slot, &value), &gamma) in out.iter_mut().zip(input).zip(weight) {
        *slot = value * scale * gamma;
    }
}

/// RMSNorm agrupada por fluxo: normaliza cada bloco de `n_embd` valores.
///
/// `residual`, `weight` e `out` usam o layout por fluxo (fluxo 0 primeiro,
/// depois fluxo 1, ...); todos têm `hc * n_embd` valores.
pub(super) fn grouped_rms_norm(
    residual: &[f32],
    weight: &[f32],
    n_embd: usize,
    epsilon: f32,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if n_embd % 8 == 0 && super::simd::available() {
        // SAFETY: AVX2/FMA detectados, `n_embd` múltiplo de 8 e os três
        // buffers têm `hc * n_embd` valores (validados pelo chamador).
        unsafe {
            super::simd::grouped_rms_norm(residual, weight, n_embd, epsilon, out);
        }
        return;
    }
    for ((x, gamma), slot) in residual
        .chunks_exact(n_embd)
        .zip(weight.chunks_exact(n_embd))
        .zip(out.chunks_exact_mut(n_embd))
    {
        rms_norm_into(x, gamma, epsilon, slot);
    }
}

/// Sigmoide estável: `1 / (1 + exp(-x))`.
pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU: `x * sigmoid(x)`.
pub(super) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// RMSNorm no lugar em cada bloco de `head_dim` valores.
///
/// Cada cabeça recebe `weight` (gama `[head_dim]`) e o mesmo `epsilon`;
/// `values.len()` precisa ser múltiplo de `head_dim`.
pub(super) fn rms_norm_heads_in_place(
    values: &mut [f32],
    head_dim: usize,
    weight: &[f32],
    epsilon: f32,
) {
    for head in values.chunks_exact_mut(head_dim) {
        let mean = head.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let scale = (mean + epsilon).sqrt().recip();
        for (slot, &gamma) in head.iter_mut().zip(weight) {
            *slot = *slot * scale * gamma;
        }
    }
}

/// Softmax estável no lugar (subtrai o máximo antes de exponenciar).
pub(super) fn softmax_in_place(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    let inv = 1.0 / sum;
    for value in values.iter_mut() {
        *value *= inv;
    }
}

// Aplica pares `(i, i + half)` com os fatores precomputados em cada cabeça.
fn apply_rope_pairs(values: &mut [f32], head_dim: usize, half: usize, factors: &[(f32, f32)]) {
    for head in values.chunks_exact_mut(head_dim) {
        for (i, &(sin, cos)) in factors.iter().enumerate() {
            let a = head[i];
            let b = head[i + half];
            head[i] = a * cos - b * sin;
            head[i + half] = a * sin + b * cos;
        }
    }
}

/// Aplica RoPE Neox (pares `(i, i + rope_dim/2)`) nas primeiras `rope_dim`
/// dimensões de cada cabeça de `head_dim`.
///
/// O ângulo do par `i` é `position * theta_scale^i` com
/// `theta_scale = theta^(-2 / rope_dim)`, acumulado em `f32` como em ggml.
pub(super) fn rope_neox(
    values: &mut [f32],
    head_dim: usize,
    rope_dim: usize,
    position: usize,
    theta: f32,
) {
    let half = rope_dim / 2;
    let theta_scale = theta.powf(-2.0 / rope_dim as f32);
    let mut current = position as f32;
    let mut factors = Vec::with_capacity(half);
    for _ in 0..half {
        let (sin, cos) = current.sin_cos();
        factors.push((sin, cos));
        current *= theta_scale;
    }
    apply_rope_pairs(values, head_dim, half, &factors);
}

/// Aplica IMRoPE (posições intercaladas por seção) nas primeiras `rope_dim`
/// dimensões de cada cabeça de `head_dim`.
///
/// `sections` são as seções do metadado `rope.dimension_sections` (`[11, 11,
/// 10, 0]` no modelo real) e `positions` são as quatro posições (t, h, w, e);
/// em texto puro as quatro são a posição do token. A escolha do eixo e o
/// acumulador das frequências seguem `ggml_mrope_cache_init`.
pub(super) fn rope_imrope(
    values: &mut [f32],
    head_dim: usize,
    rope_dim: usize,
    sections: [usize; 4],
    positions: [usize; 4],
    theta: f32,
) {
    let half = rope_dim / 2;
    let sect_dims = sections.iter().sum::<usize>();
    if sect_dims == 0 || half == 0 {
        return;
    }
    let theta_scale = theta.powf(-2.0 / rope_dim as f32);
    let mut bases = positions.map(|position| position as f32);
    let mut factors = Vec::with_capacity(half);
    for i in 0..half {
        let sector = i % sect_dims;
        let axis = if sector % 3 == 1 && sector < 3 * sections[1] {
            1
        } else if sector % 3 == 2 && sector < 3 * sections[2] {
            2
        } else if sector % 3 == 0 && sector < 3 * sections[0] {
            0
        } else {
            3
        };
        let (sin, cos) = bases[axis].sin_cos();
        factors.push((sin, cos));
        for base in &mut bases {
            *base *= theta_scale;
        }
    }
    apply_rope_pairs(values, head_dim, half, &factors);
}
