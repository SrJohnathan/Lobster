//! Passos numéricos escalares da atenção linear (delta net).

use super::super::math;

/// Aplica a conv causal depthwise a um token e atualiza o histórico.
///
/// `history` tem `(kernel - 1) * channels` valores (mais antigo primeiro);
/// `weight` tem `channels * kernel` em `c * kernel + k`; `out` recebe a
/// saída já com SiLU, como `ggml_silu(ggml_ssm_conv(...))`.
pub(super) fn conv_step(
    history: &mut [f32],
    channels: usize,
    kernel: usize,
    weight: &[f32],
    x: &[f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if kernel == 4 && channels % 8 == 0 && super::super::simd::available() {
        // SAFETY: AVX2/FMA detectados, kernel 4, `channels` múltiplo de 8 e
        // buffers com os tamanhos do contrato.
        unsafe {
            super::super::simd::conv_silu(history, channels, weight, x, out);
        }
        return;
    }
    let history_rows = kernel - 1;
    for (channel, slot) in out.iter_mut().enumerate() {
        let row = &weight[channel * kernel..(channel + 1) * kernel];
        // Mesma ordem do caminho AVX2 e do shader: tap atual primeiro
        // (multiplicação arredondada), depois os taps do histórico com FMA.
        // As linhas do histórico são as entradas `t - (kernel - 1) ..= t - 1`.
        let mut sum = x[channel] * row[history_rows];
        for (step, &w) in row[..history_rows].iter().enumerate() {
            sum = history[step * channels + channel].mul_add(w, sum);
        }
        *slot = math::lob_div(sum, 1.0 + math::exp(-sum));
    }
    if history_rows > 1 {
        history.copy_within(channels..history_rows * channels, 0);
    }
    if history_rows > 0 {
        let base = (history_rows - 1) * channels;
        history[base..base + channels].copy_from_slice(x);
    }
}

/// L2 norm por cabeça: `x / sqrt(sum(x^2) + epsilon)`.
///
/// Equivale a `scale(rms_norm(x, eps / n), 1 / sqrt(n))` do llama.cpp.
pub(super) fn l2_norm_heads(values: &mut [f32], head_dim: usize, epsilon: f32) {
    #[cfg(target_arch = "x86_64")]
    if head_dim % 8 == 0 && super::super::simd::available() {
        // SAFETY: AVX2/FMA detectados, `head_dim` múltiplo de 8 e `values`
        // com múltiplo de `head_dim` valores.
        unsafe {
            super::super::simd::l2_norm_heads(values, head_dim, epsilon);
        }
        return;
    }
    for head in values.chunks_exact_mut(head_dim) {
        let sum: f32 = head.iter().map(|value| value * value).sum();
        let scale = math::lob_inv_sqrt(sum + epsilon);
        for value in head {
            *value *= scale;
        }
    }
}

/// Softplus estável igual a `ggml_compute_softplus_f32`, com `exp`/`log`
/// determinísticos para bater bit a bit com o shader `delta_gates`.
pub(super) fn softplus(x: f32) -> f32 {
    math::softplus(x)
}

/// Executa um passo da recorrência delta net em todas as cabeças de valor.
///
/// `q` e `k` têm `n_k_heads * head_dim`; `v`, `gate`, `beta` e `out` usam as
/// `n_v_heads` cabeças (a cabeça `h` usa `q`/`k` da cabeça `h % n_k_heads`,
/// como no kernel do llama.cpp). `state` é `[n_v_heads, head_dim, head_dim]`
/// transposto (`M[j * head_dim + i] = S[i][j]`).
#[allow(clippy::too_many_arguments)]
pub(super) fn delta_recurrence(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    beta: &[f32],
    n_k_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if head_dim % 8 == 0 && super::super::simd::available() {
        // SAFETY: AVX2/FMA detectados, `head_dim` múltiplo de 8 e os buffers
        // seguem o contrato desta função.
        unsafe {
            super::super::simd::delta_recurrence(
                state, q, k, v, gate, beta, n_k_heads, head_dim, out,
            );
        }
        return;
    }
    delta_recurrence_scalar(state, q, k, v, gate, beta, n_k_heads, head_dim, out);
}

// Referência escalar usada quando o kernel AVX2 não está disponível ou
// `head_dim` não é múltiplo de 8.
#[allow(clippy::too_many_arguments)]
fn delta_recurrence_scalar(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    beta: &[f32],
    n_k_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let matrix = head_dim * head_dim;
    for head in 0..gate.len() {
        let source = (head % n_k_heads) * head_dim;
        let qh = &q[source..source + head_dim];
        let kh = &k[source..source + head_dim];
        let vh = &v[head * head_dim..(head + 1) * head_dim];
        let cell = &mut state[head * matrix..(head + 1) * matrix];
        let decay = math::exp(gate[head]);
        for value in cell.iter_mut() {
            *value *= decay;
        }
        let out_h = &mut out[head * head_dim..(head + 1) * head_dim];
        for (j, slot) in out_h.iter_mut().enumerate() {
            let row = &mut cell[j * head_dim..(j + 1) * head_dim];
            let projection: f32 = row.iter().zip(kh).map(|(a, b)| a * b).sum();
            let delta = (vh[j] - projection) * beta[head];
            for (value, &ki) in row.iter_mut().zip(kh) {
                *value += delta * ki;
            }
            let read: f32 = row.iter().zip(qh).map(|(a, b)| a * b).sum();
            *slot = read * scale;
        }
    }
}

/// RMSNorm por cabeça com gama `weight` e gate sigmoide de `z`.
pub(super) fn gated_norm_heads(
    values: &mut [f32],
    z: &[f32],
    weight: &[f32],
    head_dim: usize,
    epsilon: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if head_dim % 8 == 0 && super::super::simd::available() {
        // SAFETY: AVX2/FMA detectados, `head_dim` múltiplo de 8, `values`/`z`
        // com múltiplo de `head_dim` valores e `weight` com `head_dim`.
        unsafe {
            super::super::simd::gated_norm_heads(values, z, weight, head_dim, epsilon);
        }
        return;
    }
    for (head, gate) in values
        .chunks_exact_mut(head_dim)
        .zip(z.chunks_exact(head_dim))
    {
        let mean = math::lob_div(
            head.iter().map(|value| value * value).sum::<f32>(),
            head_dim as f32,
        );
        let scale = math::lob_inv_sqrt(mean + epsilon);
        for ((value, &gamma), &g) in head.iter_mut().zip(weight).zip(gate) {
            *value = *value * scale * gamma * math::sigmoid(g);
        }
    }
}
