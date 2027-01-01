//! Estado inicial e utilidades do caminho especulativo MTP.

use lobster_llm_models::ModelError;
use lobster_llm_models::qwen4::{Qwen4Cache, Qwen4Model, Qwen4MtpCache, Qwen4MtpWorkspace};

use crate::error::RuntimeError;
use crate::sampling::SamplingParams;

// Estado inicial do laço especulativo após o prefill do prompt.
pub(super) struct MtpStart {
    pub(super) pending_token: u32,
    pub(super) pending_logits: Vec<f32>,
    pub(super) pending_h_last: Vec<f32>,
    pub(super) mtp_cache: Qwen4MtpCache,
    pub(super) mtp_workspace: Qwen4MtpWorkspace,
}

// Prefill do prompt no tronco e no MTP; devolve estado inicial do laço.
//
// `cpu` roda o tronco/lote e o `gpu` os densos do plano (no caminho CPU os
// dois são o mesmo backend). Com `hybrid`, o cache MTP nasce em q4_0, o
// formato dos buffers residentes do plano; sem ele, o padrão do host.
pub(super) fn prefill_mtp(
    cpu: &dyn lobster_core_backend::Backend,
    gpu: &dyn lobster_core_backend::Backend,
    hybrid: bool,
    model: &Qwen4Model,
    cache: &mut Qwen4Cache,
    prompt: &[u32],
) -> Result<MtpStart, RuntimeError> {
    let mut workspace = model.workspace()?;
    let trunk =
        model.forward_tokens_with_h_nextn_hybrid(cpu, gpu, prompt, cache, &mut workspace)?;
    let n_embd = model.config().n_embd;
    let hc_dim = model.config().hc_count * n_embd;
    let last_hidden = &trunk.hidden[trunk.hidden.len() - n_embd..];
    let pending_logits = model.logits(gpu, last_hidden)?;
    let pending_token = argmax_logits(&pending_logits)?;
    let last_offset = trunk.h_nextn.len() - hc_dim;
    let pending_h_last = trunk.h_nextn[last_offset..].to_vec();
    let mut mtp_cache = if hybrid {
        model.mtp_cache_with_dtypes(
            cache.capacity(),
            crate::KvCacheDtype::Q4_0,
            crate::KvCacheDtype::Q4_0,
        )?
    } else {
        model.mtp_cache(cache.capacity())?
    };
    let mut shifted = vec![0.0f32; prompt.len() * hc_dim];
    let copy = (prompt.len().saturating_sub(1)) * hc_dim;
    if copy > 0 {
        shifted[hc_dim..hc_dim + copy].copy_from_slice(&trunk.h_nextn[..copy]);
    }
    let _ = model.mtp_forward_tokens_hybrid(cpu, gpu, prompt, &shifted, &mut mtp_cache)?;
    let mtp_workspace = model.mtp_workspace()?;
    Ok(MtpStart {
        pending_token,
        pending_logits,
        pending_h_last,
        mtp_cache,
        mtp_workspace,
    })
}

// Escolhe o maior logit finito mantendo o menor índice em empates.
pub(super) fn argmax_logits(logits: &[f32]) -> Result<u32, RuntimeError> {
    let mut best: Option<(usize, f32)> = None;
    for (index, &value) in logits.iter().enumerate() {
        if value.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, current)| value > current) {
            best = Some((index, value));
        }
    }
    let (index, _) = best.ok_or(ModelError::InvalidConfig("logits sem valores numéricos"))?;
    u32::try_from(index).map_err(|_| ModelError::InvalidConfig("índice de token excede u32").into())
}

// Restringe o caminho especulativo a greedy sem penalidades.
pub(super) fn is_plain_greedy(sampling: &SamplingParams) -> bool {
    (sampling.temperature <= 0.0 || sampling.top_k == 1)
        && sampling.repetition_penalty == 1.0
        && sampling.frequency_penalty == 0.0
        && sampling.presence_penalty == 0.0
}

pub(super) fn mtp_enabled() -> bool {
    std::env::var("LOBSTER_QWEN4_MTP")
        .map(|value| {
            matches!(
                value.to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
        .unwrap_or(false)
}

pub(super) fn mtp_stats_enabled() -> bool {
    std::env::var("LOBSTER_QWEN4_MTP_STATS")
        .map(|value| value != "0" && !value.is_empty())
        .unwrap_or(false)
}

pub(super) fn mtp_trace_enabled() -> bool {
    std::env::var("LOBSTER_QWEN4_MTP_TRACE")
        .map(|value| value != "0" && !value.is_empty())
        .unwrap_or(false)
}

// Quantidade padrão de rascunhos por rodada.
//
// Medição intercalada no Qwen4 real (4 threads em P-cores, 48 tokens):
// rascunho 1 e 2 ficam dentro do ruído do greedy (~6,5-7,0 tok/s) e o
// rascunho 3 perde ~20% porque a aceitação cai (29/60 contra 20/28) e
// cada rascunho ainda paga a projeção de logits (~540 MB de pesos Q8_0).
pub(super) fn mtp_max_drafts() -> usize {
    std::env::var("LOBSTER_QWEN4_MTP_DRAFT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1)
        .min(16)
}
