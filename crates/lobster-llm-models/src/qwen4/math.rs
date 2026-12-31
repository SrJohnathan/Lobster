//! Operações escalares de referência compartilhadas pelo Qwen4.
//!
//! As funções transcendentais (`exp`, `log`, `sigmoid`, `silu`, `softplus`)
//! são determinísticas e espelham bit a bit os helpers `lob_*` de
//! `crates/lobster-core-vulkan/shaders/common_math.wgsl`, usados pelos shaders
//! do plano Vulkan. Assim o caminho híbrido reproduz exatamente o CPU, que é a
//! referência de paridade da F2.

// Constantes f32 exatas dos polinômios (mesmos bits dos literais dos shaders).
const LOG2_E: f32 = std::f32::consts::LOG2_E;
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const LN2: f32 = std::f32::consts::LN_2;
const SQRT2: f32 = std::f32::consts::SQRT_2;
const EXP_MIN: f32 = -87.0;
const EXP_MAX: f32 = 88.0;

/// Exponencial determinístico (polinômio de Cephes grau 6, erro relativo
/// máximo ~2,5e-7 em `[-87, 88]`), idêntico ao `exp_ps` AVX2 e ao `lob_exp`
/// dos shaders. Fora do intervalo satura nos extremos.
pub(super) fn exp(x: f32) -> f32 {
    let clamped = x.clamp(EXP_MIN, EXP_MAX);
    let n = (clamped * LOG2_E).round_ties_even();
    let mut r = (-n).mul_add(LN2_HI, clamped);
    r = (-n).mul_add(LN2_LO, r);
    let mut p = 1.0f32 / 720.0;
    p = p.mul_add(r, 1.0 / 120.0);
    p = p.mul_add(r, 1.0 / 24.0);
    p = p.mul_add(r, 1.0 / 6.0);
    p = p.mul_add(r, 0.5);
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);
    let exponent = (n as i32 + 127) as u32;
    let pow2n = f32::from_bits(exponent << 23);
    p * pow2n
}

/// Logaritmo natural determinístico (`x > 0`), com redução para
/// `[sqrt(1/2), sqrt(2)]` e série `2 * (u + u^3/3 + ... + u^11/11)` em
/// `u = (m - 1) / (m + 1)`. Idêntico ao `lob_log` dos shaders.
pub(super) fn log(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut exponent = ((bits >> 23) & 0xff) as i32 - 127;
    let mut mantissa = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if mantissa > SQRT2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    let u = lob_div(mantissa - 1.0, mantissa + 1.0);
    let u2 = u * u;
    let mut p = 1.0f32 / 11.0;
    p = p.mul_add(u2, 1.0 / 9.0);
    p = p.mul_add(u2, 1.0 / 7.0);
    p = p.mul_add(u2, 1.0 / 5.0);
    p = p.mul_add(u2, 1.0 / 3.0);
    p = p.mul_add(u2, 1.0);
    let ln_m = 2.0 * (u * p);
    (exponent as f32).mul_add(LN2, ln_m)
}

/// `ln(1 + x)` determinístico: `log(1 + x)`, como nos shaders.
pub(super) fn ln_1p(x: f32) -> f32 {
    log(1.0 + x)
}

/// Softplus determinístico: `x` para `x > 20`, senão `ln(1 + exp(x))`.
pub(super) fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { ln_1p(exp(x)) }
}

/// Recíproco determinístico: dois passos de Newton com FMA exato sobre
/// `1 / x`, idêntico ao `lob_recip` dos shaders do plano Vulkan.
pub(super) fn lob_recip(x: f32) -> f32 {
    let y0 = 1.0 / x;
    let y1 = (-y0).mul_add(x, 1.0).mul_add(y0, y0);
    (-y1).mul_add(x, 1.0).mul_add(y1, y1)
}

/// Divisão determinística `a / b` via recíproco corrigido, idêntica ao
/// `lob_div` dos shaders do plano Vulkan.
pub(super) fn lob_div(a: f32, b: f32) -> f32 {
    let y = lob_recip(b);
    let q0 = a * y;
    let r = (-q0).mul_add(b, a);
    r.mul_add(y, q0)
}

/// `1 / sqrt(a)` determinístico, idêntico ao `lob_inv_sqrt` dos shaders:
/// Newton sobre a aproximação por bit hack, operação por operação. É a
/// escala das RMSNorms do tronco nos dois lados (CPU escalar/AVX2 e plano
/// Vulkan) — corrigir o `sqrt` do driver com um passo de Newton não
/// reproduz o arredondamento de `sqrt().recip()` de forma confiável.
///
/// Pré-condição prática: `a` finito e positivo (nas normas, `a` é soma de
/// quadrados mais epsilon). Para `a == 0` o resultado é finito e grande,
/// não infinito como em `sqrt().recip()`.
pub(super) fn lob_inv_sqrt(a: f32) -> f32 {
    let mut y = f32::from_bits(0x5f37_59df - (a.to_bits() >> 1));
    for _ in 0..3 {
        let t = (0.5 * a) * y;
        let term = (-t).mul_add(y, 1.5);
        y *= term;
    }
    y
}

/// RMSNorm de um fluxo: `out[i] = input[i] * weight[i] / sqrt(mean(x^2) + eps)`.
///
/// `input`, `weight` e `out` têm o mesmo comprimento; a média dos quadrados é
/// calculada em `f32` na ordem linear, como na referência escalar.
pub(super) fn rms_norm_into(input: &[f32], weight: &[f32], epsilon: f32, out: &mut [f32]) {
    let mean = lob_div(input.iter().map(|v| v * v).sum::<f32>(), input.len() as f32);
    let scale = lob_inv_sqrt(mean + epsilon);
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

/// Sigmoide estável: `1 / (1 + exp(-x))` com o expoente determinístico.
pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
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
        let mean = lob_div(head.iter().map(|v| v * v).sum::<f32>(), head_dim as f32);
        let scale = lob_inv_sqrt(mean + epsilon);
        for (slot, &gamma) in head.iter_mut().zip(weight) {
            *slot = *slot * scale * gamma;
        }
    }
}

/// Softmax estável no lugar (subtrai o máximo antes de exponenciar).
///
/// Usa o `exp` determinístico e o `lob_recip` (os mesmos de
/// `attention_selected_q4_0.wgsl`), para a atenção QSA do plano Vulkan bater
/// bit a bit com a do CPU.
pub(super) fn softmax_in_place(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = exp(*value - max);
        sum += *value;
    }
    let inv = lob_recip(sum);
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
