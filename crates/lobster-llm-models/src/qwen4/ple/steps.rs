//! Passos numéricos escalares do PLE: gate por fluxo e conv dilatada.

use super::super::math;

/// Calcula o gate de cada fluxo: `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`.
///
/// `s` é o produto escalar entre a chave normalizada e a query normalizada
/// dividido por `sqrt(n_embd)`; `gate` recebe um valor por fluxo.
pub(super) fn gate_streams(key: &[f32], query: &[f32], n_embd: usize, gate: &mut [f32]) {
    let scale = 1.0 / (n_embd as f32).sqrt();
    for ((key_stream, query_stream), slot) in key
        .chunks_exact(n_embd)
        .zip(query.chunks_exact(n_embd))
        .zip(gate.iter_mut())
    {
        let s = key_stream
            .iter()
            .zip(query_stream)
            .map(|(a, b)| a * b)
            .sum::<f32>()
            * scale;
        let magnitude = s.abs().max(1e-6).sqrt();
        let sign = if s > 0.0 {
            1.0
        } else if s < 0.0 {
            -1.0
        } else {
            0.0
        };
        *slot = math::sigmoid(sign * magnitude);
    }
}

/// Aplica a conv causal depthwise dilatada a um token e atualiza o histórico.
///
/// `history` tem `(kernel - 1) * dilation` linhas de `channels` valores (mais
/// antiga primeiro); `weight` tem `channels * kernel` em `c * kernel + k`;
/// `out` recebe a saída já com SiLU. A saída é
/// `sum_k w[k, c] * x[c, t - (kernel - 1 - k) * dilation]`.
pub(super) fn conv_step(
    history: &mut [f32],
    channels: usize,
    kernel: usize,
    dilation: usize,
    weight: &[f32],
    x: &[f32],
    out: &mut [f32],
) {
    let rows = (kernel - 1) * dilation;
    for (channel, slot) in out.iter_mut().enumerate() {
        let w = &weight[channel * kernel..(channel + 1) * kernel];
        let mut sum = 0.0f32;
        for step in 0..kernel - 1 {
            // As linhas do histórico são `t - rows ..= t - 1`.
            sum += w[step] * history[(step * dilation) * channels + channel];
        }
        sum += w[kernel - 1] * x[channel];
        *slot = math::silu(sum);
    }
    if rows > 1 {
        history.copy_within(channels..rows * channels, 0);
    }
    if rows > 0 {
        let base = (rows - 1) * channels;
        history[base..base + channels].copy_from_slice(x);
    }
}
