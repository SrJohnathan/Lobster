//! Hyper-connections no plano Vulkan: `mix` (norm agrupada, posto baixo, gate
//! e mistura) sobre correntes residuais residentes.

use lobster_core_backend::{DevicePlan, DeviceTensorId};
use lobster_core_tensor::Shape;

use crate::error::ModelError;

use super::super::hc::{HcInjectRef, HcMixer};
use super::alloc;

/// Saída do `mix` no plano: entrada do bloco `[n_embd]` e, quando o mixer tem
/// injeção, os `hc` pesos de injeção já escalados por `1 / hc`.
pub(crate) struct MixOutput {
    pub(crate) mixed: DeviceTensorId,
    pub(crate) inject: Option<DeviceTensorId>,
}

/// Executa o `mix` das `hc` correntes residuais no plano.
///
/// `residual` é F32 `[hc, n_embd]`; a ordem das operações é a mesma de
/// `HcMixer::mix`: norm agrupada, `down` (com a injeção combinada ou
/// separada), `silu(lo / hc)`, `up` e a mistura com gate sigmoide.
pub(crate) fn mix(
    plan: &mut dyn DevicePlan,
    mixer: &HcMixer,
    residual: DeviceTensorId,
) -> Result<MixOutput, ModelError> {
    let n = mixer.n_embd();
    let hc = mixer.hc();
    let low = mixer.low_rank();
    let inv_hc = 1.0 / hc as f32;
    let xn = alloc(plan, &[hc, n])?;
    plan.rms_norm_grouped(residual, mixer.norm_tensor(), n, mixer.epsilon(), xn)?;
    // `mat_vec` exige entrada rank 1 `[hc * n]`.
    plan.reshape(xn, Shape::new(vec![hc * n]))?;
    let (lo_in, inject) = match mixer.inject_ref() {
        HcInjectRef::Combined => {
            let down = alloc(plan, &[low + hc])?;
            plan.mat_vec(mixer.down_weight(), xn, down)?;
            let lo_in = alloc(plan, &[low])?;
            plan.copy_region(down, 0, lo_in, 0, low * 4)?;
            let inject_raw = alloc(plan, &[hc])?;
            plan.copy_region(down, low * 4, inject_raw, 0, hc * 4)?;
            let inject = alloc(plan, &[hc])?;
            plan.scale(inject_raw, inv_hc, inject)?;
            (lo_in, Some(inject))
        }
        HcInjectRef::Separate(weight) => {
            let lo_in = alloc(plan, &[low])?;
            plan.mat_vec(mixer.down_weight(), xn, lo_in)?;
            let inject_raw = alloc(plan, &[hc])?;
            plan.mat_vec(weight, xn, inject_raw)?;
            let inject = alloc(plan, &[hc])?;
            plan.scale(inject_raw, inv_hc, inject)?;
            (lo_in, Some(inject))
        }
        HcInjectRef::Absent => {
            let lo_in = alloc(plan, &[low])?;
            plan.mat_vec(mixer.down_weight(), xn, lo_in)?;
            (lo_in, None)
        }
    };
    let lo = alloc(plan, &[low])?;
    plan.silu_scaled(lo_in, inv_hc, lo)?;
    let gate = alloc(plan, &[hc * n])?;
    plan.mat_vec(mixer.up_weight(), lo, gate)?;
    let mixed = alloc(plan, &[n])?;
    plan.hc_sigmoid_mix(xn, gate, hc, n, inv_hc, mixed)?;
    Ok(MixOutput { mixed, inject })
}
