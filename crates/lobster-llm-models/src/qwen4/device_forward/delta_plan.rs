//! Atenção delta net no plano Vulkan: projeções `qkv`/`z` e `beta`/`alpha`
//! (Q8_0 exato), conv causal com histórico persistente, L2 norm, portões,
//! recorrência com estado persistente, norma com gate e `ssm_out`.
//!
//! As projeções têm versão em lote (`projections_batch`, `mat_mul` sobre
//! `[batch, n_embd]`) para o lote multi-token do plano; a recorrência segue
//! por token, em sequência dentro do mesmo commit (o estado e o histórico
//! são atualizados token a token, como no decode).

use lobster_core_backend::{DevicePlan, DeviceTensorId};

use crate::error::ModelError;

use super::super::delta_net::{BetaAlphaWeights, DeltaNetLayer, QkvzWeights};
use super::alloc;

/// Projeções brutas de um token: `qkv` `[channels]`, `z` `[value_dim]` e
/// `raw` `[beta | alpha]` crus, antes dos portões.
struct Projections {
    qkv: DeviceTensorId,
    z: DeviceTensorId,
    raw: DeviceTensorId,
}

/// Projeções brutas em lote (`[batch, ...]`), prontas para fatiar por token.
pub(crate) struct BatchProjections {
    pub(crate) qkv: DeviceTensorId,
    pub(crate) z: DeviceTensorId,
    pub(crate) raw: DeviceTensorId,
}

/// Executa uma camada delta net sobre a entrada residente `mixed` (`[n_embd]`)
/// e devolve a saída `[n_embd]` no dispositivo.
///
/// `history` e `state` são os tensores persistentes da camada (obtidos por
/// `attach_delta_state`); a recorrência os atualiza no lugar.
pub(crate) fn attention(
    plan: &mut dyn DevicePlan,
    layer: &DeltaNetLayer,
    mixed: DeviceTensorId,
    history: DeviceTensorId,
    state: DeviceTensorId,
) -> Result<DeviceTensorId, ModelError> {
    let projections = projections(plan, layer, mixed)?;
    recurrence_token(
        plan,
        layer,
        projections.qkv,
        projections.z,
        projections.raw,
        history,
        state,
    )
}

/// Projeções de um token por `mat_vec` (caminho de decode).
fn projections(
    plan: &mut dyn DevicePlan,
    layer: &DeltaNetLayer,
    mixed: DeviceTensorId,
) -> Result<Projections, ModelError> {
    let channels = layer.channels;
    let value_dim = layer.value_dim;
    let n_v = layer.n_v_heads;
    // Projeções `qkv` e `z`, combinadas (`attn_qkv_gate`) ou separadas.
    let (qkv, z) = match &layer.qkvz {
        QkvzWeights::Merged(weight) => {
            let all = alloc(plan, &[channels + value_dim])?;
            plan.mat_vec(weight, mixed, all)?;
            let qkv = alloc(plan, &[channels])?;
            plan.copy_region(all, 0, qkv, 0, channels * 4)?;
            let z = alloc(plan, &[value_dim])?;
            plan.copy_region(all, channels * 4, z, 0, value_dim * 4)?;
            (qkv, z)
        }
        QkvzWeights::Separate { qkv, gate } => {
            let qkv_id = alloc(plan, &[channels])?;
            plan.mat_vec(qkv, mixed, qkv_id)?;
            let z_id = alloc(plan, &[value_dim])?;
            plan.mat_vec(gate, mixed, z_id)?;
            (qkv_id, z_id)
        }
    };
    // `beta` e `alpha` crus no layout `[beta | alpha]`.
    let raw = alloc(plan, &[2 * n_v])?;
    match &layer.beta_alpha {
        BetaAlphaWeights::Merged(weight) => plan.mat_vec(weight, mixed, raw)?,
        BetaAlphaWeights::Separate { beta, alpha } => {
            let beta_raw = alloc(plan, &[n_v])?;
            plan.mat_vec(beta, mixed, beta_raw)?;
            let alpha_raw = alloc(plan, &[n_v])?;
            plan.mat_vec(alpha, mixed, alpha_raw)?;
            plan.copy_region(beta_raw, 0, raw, 0, n_v * 4)?;
            plan.copy_region(alpha_raw, 0, raw, n_v * 4, n_v * 4)?;
        }
    };
    Ok(Projections { qkv, z, raw })
}

/// Projeções de `batch` tokens por `mat_mul` (o peso é lido uma vez para o
/// lote inteiro), no estilo Runner do Gemma 4.
pub(crate) fn projections_batch(
    plan: &mut dyn DevicePlan,
    layer: &DeltaNetLayer,
    mixed: DeviceTensorId,
    batch: usize,
) -> Result<BatchProjections, ModelError> {
    let channels = layer.channels;
    let value_dim = layer.value_dim;
    let n_v = layer.n_v_heads;
    let (qkv, z) = match &layer.qkvz {
        QkvzWeights::Merged(weight) => {
            let all = alloc(plan, &[batch, channels + value_dim])?;
            plan.mat_mul(weight, mixed, all)?;
            let qkv = alloc(plan, &[batch, channels])?;
            plan.copy_rows(
                all,
                0,
                (channels + value_dim) * 4,
                qkv,
                0,
                channels * 4,
                batch,
            )?;
            let z = alloc(plan, &[batch, value_dim])?;
            plan.copy_rows(
                all,
                channels * 4,
                (channels + value_dim) * 4,
                z,
                0,
                value_dim * 4,
                batch,
            )?;
            (qkv, z)
        }
        QkvzWeights::Separate { qkv, gate } => {
            let qkv_id = alloc(plan, &[batch, channels])?;
            plan.mat_mul(qkv, mixed, qkv_id)?;
            let z_id = alloc(plan, &[batch, value_dim])?;
            plan.mat_mul(gate, mixed, z_id)?;
            (qkv_id, z_id)
        }
    };
    let raw = alloc(plan, &[batch, 2 * n_v])?;
    match &layer.beta_alpha {
        BetaAlphaWeights::Merged(weight) => plan.mat_mul(weight, mixed, raw)?,
        BetaAlphaWeights::Separate { beta, alpha } => {
            let beta_all = alloc(plan, &[batch, n_v])?;
            plan.mat_mul(beta, mixed, beta_all)?;
            let alpha_all = alloc(plan, &[batch, n_v])?;
            plan.mat_mul(alpha, mixed, alpha_all)?;
            plan.copy_rows(beta_all, 0, n_v * 4, raw, 0, n_v * 4, batch)?;
            plan.copy_rows(alpha_all, 0, n_v * 4, raw, n_v * 4, n_v * 4, batch)?;
        }
    };
    Ok(BatchProjections { qkv, z, raw })
}

/// Portões, conv causal, recorrência e saída de um token, a partir das suas
/// projeções brutas fatiadas. O histórico e o estado são atualizados no
/// lugar, na ordem em que os tokens são encadeados no mesmo commit.
pub(crate) fn recurrence_token(
    plan: &mut dyn DevicePlan,
    layer: &DeltaNetLayer,
    qkv: DeviceTensorId,
    z: DeviceTensorId,
    raw: DeviceTensorId,
    history: DeviceTensorId,
    state: DeviceTensorId,
) -> Result<DeviceTensorId, ModelError> {
    let channels = layer.channels;
    let value_dim = layer.value_dim;
    let key_dim = layer.key_dim;
    let n_v = layer.n_v_heads;
    let n_k = layer.n_k_heads;
    let head_dim = layer.head_dim;
    let beta = alloc(plan, &[n_v])?;
    let gate = alloc(plan, &[n_v])?;
    plan.delta_gates(raw, layer.dt_tensor(), layer.ssm_a_tensor(), beta, gate)?;
    // Conv causal com SiLU; o histórico é atualizado no lugar.
    let conv = alloc(plan, &[channels])?;
    plan.delta_conv_silu(
        qkv,
        layer.conv_weight(),
        history,
        channels,
        layer.conv_kernel,
        conv,
    )?;
    // `conv` é `[q | k | v]`; q e k vão normalizados por cabeça.
    let q = alloc(plan, &[key_dim])?;
    plan.copy_region(conv, 0, q, 0, key_dim * 4)?;
    let k = alloc(plan, &[key_dim])?;
    plan.copy_region(conv, key_dim * 4, k, 0, key_dim * 4)?;
    let v = alloc(plan, &[value_dim])?;
    plan.copy_region(conv, 2 * key_dim * 4, v, 0, value_dim * 4)?;
    plan.l2_norm_heads(q, n_k, head_dim, layer.rms_epsilon)?;
    plan.l2_norm_heads(k, n_k, head_dim, layer.rms_epsilon)?;
    let recurrent = alloc(plan, &[value_dim])?;
    plan.delta_recurrence(state, q, k, v, gate, beta, n_k, head_dim, recurrent)?;
    let gated = alloc(plan, &[value_dim])?;
    plan.gated_norm_heads(
        recurrent,
        z,
        layer.norm_tensor(),
        head_dim,
        layer.rms_epsilon,
        gated,
    )?;
    let out = alloc(plan, &[layer.n_embd])?;
    plan.mat_vec(&layer.output, gated, out)?;
    Ok(out)
}
