//! Funções numéricas do roteamento MoE (softmax, top-k, pesos e sigmoide).

/// Menor soma de pesos aceita na renormalização (menor normal F16, 2^-14).
pub(crate) const MIN_WEIGHT_SUM: f32 = 6.103_515_6e-5;

/// Softmax estável sobre `logits`, gravado em `probs` (mesmo comprimento).
pub(crate) fn softmax_into(logits: &[f32], probs: &mut Vec<f32>) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    probs.clear();
    probs.extend(logits.iter().map(|&value| (value - max).exp()));
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for prob in probs.iter_mut() {
            *prob /= sum;
        }
    }
}

/// Seleciona os `k` maiores valores; empate escolhe o menor índice.
pub(crate) fn select_top_k(
    probs: &[f32],
    k: usize,
    order: &mut Vec<usize>,
    selected: &mut Vec<(usize, f32)>,
) {
    order.clear();
    order.extend(0..probs.len());
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    selected.clear();
    selected.extend(order.iter().take(k).map(|&index| (index, probs[index])));
}

/// Renormaliza os pesos escolhidos pela soma clampada e aplica `weight_scale`
/// quando diferente de 0 e 1 (mesma regra do `build_moe_ffn`).
pub(crate) fn finalize_weights(selected: &mut [(usize, f32)], weight_scale: f32) {
    let sum: f32 = selected.iter().map(|&(_, weight)| weight).sum();
    let denom = sum.max(MIN_WEIGHT_SUM);
    let scale = if weight_scale != 0.0 && weight_scale != 1.0 {
        weight_scale
    } else {
        1.0
    };
    for (_, weight) in selected.iter_mut() {
        *weight = *weight / denom * scale;
    }
}

/// Sigmoide estável em F32.
pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let exp = x.exp();
        exp / (1.0 + exp)
    }
}
