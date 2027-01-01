//! Geração especulativa greedy do Qwen4 com o bloco MTP (`nextn`).
//!
//! Ativada por `LOBSTER_QWEN4_MTP=1` e restrita a amostragem greedy sem
//! penalidades (`temperature <= 0` ou `top_k == 1`, sem penalidades). O bloco
//! MTP rascunha até `LOBSTER_QWEN4_MTP_DRAFT` tokens (padrão 1), o tronco
//! verifica o lote e os tokens aceitos são emitidos; em rejeição parcial o
//! estado recorrente do tronco é restaurado e o prefixo aceito é reprocessado.
//! No caminho híbrido Vulkan o rascunho roda no plano residente, a
//! verificação/replay em lote vai ao plano em lote (uma submissão por
//! camada) e o catch-up do cache MTP token a token no plano.

use lobster_llm_models::ModelError;
use lobster_llm_models::qwen4::{Qwen4RecurrentSnapshot, Qwen4Workspace};

use crate::error::RuntimeError;
use crate::model_dispatch::{Cache, Model};
use crate::runtime::{Runtime, Session};
use crate::sampling::{GenerationConfig, SampledToken, Sampler, SamplingParams};

mod gemma4;
mod support;
use support::{
    MtpStart, argmax_logits, is_plain_greedy, mtp_enabled, mtp_max_drafts, mtp_stats_enabled,
    mtp_trace_enabled, prefill_mtp,
};

// Assinatura comum dos dois caminhos de geração.
trait TokenSink {
    fn emit(&mut self, token: u32, sampled: Option<&SampledToken>) -> bool;
}

struct PlainSink<F: FnMut(u32) -> bool>(F);

impl<F: FnMut(u32) -> bool> TokenSink for PlainSink<F> {
    fn emit(&mut self, token: u32, _sampled: Option<&SampledToken>) -> bool {
        (self.0)(token)
    }
}

struct LogprobsSink<F: FnMut(&SampledToken) -> bool>(F);

impl<F: FnMut(&SampledToken) -> bool> TokenSink for LogprobsSink<F> {
    fn emit(&mut self, _token: u32, sampled: Option<&SampledToken>) -> bool {
        match sampled {
            Some(value) => (self.0)(value),
            None => true,
        }
    }
}

impl Runtime {
    // Ativa MTP Gemma 4 para prompts novos quando há assistant compatível.
    pub(super) fn can_use_gemma4_mtp(&self, session: &Session, sampling: &SamplingParams) -> bool {
        gemma4::can_use(self, session, sampling)
    }

    /// Gera greedy usando o assistant Gemma 4 e verificação pelo modelo-alvo.
    pub(super) fn generate_gemma4_mtp<F>(
        &self,
        session: &mut Session,
        prompt: &[u32],
        config: &GenerationConfig,
        on_token: F,
    ) -> Result<Vec<u32>, RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        gemma4::generate(self, session, prompt, config, on_token)
    }

    // Indica se o caminho especulativo MTP pode atender esta geração.
    pub(super) fn can_use_qwen4_mtp(&self, session: &Session, sampling: &SamplingParams) -> bool {
        if !(mtp_enabled() || self.mtp_drafts.is_some()) || !session.is_empty() {
            return false;
        }
        // No caminho híbrido (Vulkan + tronco CPU) o rascunho roda no plano
        // residente e a verificação pelo tronco híbrido; sem plano, os
        // mesmos métodos caem para o CPU com o estado sincronizado.
        let has_mtp = matches!(&self.model, Model::Qwen4(model) if model.has_mtp());
        has_mtp && is_plain_greedy(sampling)
    }

    /// Gera tokens greedy pelo caminho especulativo MTP do Qwen4.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Runtime::generate`].
    pub(super) fn generate_qwen4_mtp<F>(
        &self,
        session: &mut Session,
        prompt: &[u32],
        config: &GenerationConfig,
        mut sampler: Sampler,
        on_token: F,
    ) -> Result<Vec<u32>, RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        let mut sink = PlainSink(on_token);
        self.run_qwen4_mtp(session, prompt, config, &mut sampler, None, &mut sink)
    }

    /// Gera tokens greedy com logprobs pelo caminho especulativo MTP.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Runtime::generate_with_logprobs`].
    pub(super) fn generate_qwen4_mtp_with_logprobs<F>(
        &self,
        session: &mut Session,
        prompt: &[u32],
        config: &GenerationConfig,
        mut sampler: Sampler,
        top_logprobs: usize,
        on_token: F,
    ) -> Result<Vec<u32>, RuntimeError>
    where
        F: FnMut(&SampledToken) -> bool,
    {
        let mut sink = LogprobsSink(on_token);
        self.run_qwen4_mtp(
            session,
            prompt,
            config,
            &mut sampler,
            Some(top_logprobs),
            &mut sink,
        )
    }

    // Núcleo da geração especulativa: prefill do tronco + MTP, laço de
    // rascunho/verificação e sincronização dos caches.
    fn run_qwen4_mtp<S: TokenSink>(
        &self,
        session: &mut Session,
        prompt: &[u32],
        config: &GenerationConfig,
        sampler: &mut Sampler,
        top_logprobs: Option<usize>,
        sink: &mut S,
    ) -> Result<Vec<u32>, RuntimeError> {
        let gpu = self.backend.as_ref();
        // No caminho híbrido o tronco e o lote MTP rodam no CPU dedicado e os
        // densos, o rascunho e os logits no Vulkan; fora dele, os dois lados
        // são o backend único, como antes.
        let cpu = self
            .cpu_trunk
            .as_ref()
            .map(|backend| backend.as_ref())
            .unwrap_or(gpu);
        let hybrid = self.cpu_trunk.is_some();
        let (model, cache) = match (&self.model, &mut session.cache) {
            (Model::Qwen4(model), Cache::Qwen4(cache)) => (model.as_ref(), cache.as_mut()),
            _ => {
                return Err(ModelError::InvalidConfig("caminho MTP exige Qwen4").into());
            }
        };
        let MtpStart {
            pending_token,
            pending_logits,
            pending_h_last,
            mut mtp_cache,
            mut mtp_workspace,
        } = prefill_mtp(cpu, gpu, hybrid, model, cache, prompt)?;
        let mut emitted = Vec::new();
        let mut pending_token = pending_token;
        let mut pending_logits = pending_logits;
        let mut pending_h_last = pending_h_last;
        let n_embd = model.config().n_embd;
        let hc_dim = model.config().hc_count * n_embd;
        let vocab = model.config().n_vocab;
        let max_new = config.max_new_tokens;
        let mut context = if top_logprobs.is_some() {
            prompt.to_vec()
        } else {
            Vec::new()
        };
        // O instantâneo recorrente lê o host: no híbrido o estado pode estar
        // só no dispositivo depois do prefill/passo anterior.
        model.sync_cache_to_host(gpu, cache)?;
        let mut snapshot: Qwen4RecurrentSnapshot = cache.snapshot_recurrent();
        let mut workspace: Qwen4Workspace = model.workspace()?;
        let mut rounds = 0usize;
        let mut drafts_total = 0usize;
        let mut drafts_accepted = 0usize;

        while emitted.len() < max_new {
            // O token pendente foi escolhido pelos logits do último estado
            // confirmado e ainda não está no cache do tronco.
            if config.eos_tokens.contains(&pending_token) {
                break;
            }
            let sampled = match top_logprobs {
                Some(top) => Some(sampler.sample_with_logprobs(&pending_logits, &context, top)?),
                None => None,
            };
            emitted.push(pending_token);
            if top_logprobs.is_some() {
                context.push(pending_token);
            }
            let keep = sink.emit(pending_token, sampled.as_ref());
            if !keep || emitted.len() >= max_new {
                break;
            }

            let start = cache.len();
            let capacity = cache.capacity();
            if start >= capacity {
                return Err(ModelError::ContextLengthExceeded { capacity }.into());
            }
            let max_drafts = self
                .mtp_drafts
                .unwrap_or_else(mtp_max_drafts)
                .min(capacity - start - 1);
            mtp_cache.truncate(start)?;
            let mut drafts = Vec::with_capacity(max_drafts);
            let mut draft_token = pending_token;
            let mut draft_h = pending_h_last.clone();
            for _ in 0..max_drafts {
                let _ = model.mtp_forward_token_hybrid(
                    cpu,
                    gpu,
                    draft_token,
                    &draft_h,
                    &mut mtp_cache,
                    &mut mtp_workspace,
                )?;
                let logits = model.logits(gpu, mtp_workspace.hidden())?;
                let candidate = argmax_logits(&logits)?;
                if config.eos_tokens.contains(&candidate) {
                    break;
                }
                drafts.push(candidate);
                draft_token = candidate;
                draft_h = mtp_workspace.h_nextn().to_vec();
            }
            let k = drafts.len();
            drafts_total += k;
            let mut batch = Vec::with_capacity(k + 1);
            batch.push(pending_token);
            batch.extend_from_slice(&drafts);
            if k > 0 {
                model.sync_cache_to_host(gpu, cache)?;
                cache.save_recurrent_into(&mut snapshot)?;
            }
            rounds += 1;
            let verification = model.forward_tokens_with_h_nextn_hybrid(
                cpu,
                gpu,
                &batch,
                cache,
                &mut workspace,
            )?;
            let logits = model.logits_batch(gpu, &verification.hidden, batch.len())?;
            let mut accepted = 0usize;
            while accepted < k {
                let row = &logits[accepted * vocab..(accepted + 1) * vocab];
                if argmax_logits(row)? != drafts[accepted] {
                    break;
                }
                accepted += 1;
            }
            let bonus_row = &logits[accepted * vocab..(accepted + 1) * vocab];
            let bonus = argmax_logits(bonus_row)?;
            drafts_accepted += accepted;
            if mtp_trace_enabled() {
                eprintln!(
                    "qwen4 mtp round {rounds}: pending={pending_token} drafts={drafts:?} accepted={accepted} bonus={bonus} start={start}"
                );
            }

            // Em rejeição parcial, volta ao snapshot e reprocessa o prefixo
            // aceito para reconstruir o estado recorrente do tronco.
            let (h_rows, accepted_h) = if accepted < k {
                cache.restore_recurrent(&snapshot, start)?;
                let replay = model.forward_tokens_with_h_nextn_hybrid(
                    cpu,
                    gpu,
                    &batch[..=accepted],
                    cache,
                    &mut workspace,
                )?;
                let next_h = replay.h_nextn[accepted * hc_dim..(accepted + 1) * hc_dim].to_vec();
                (replay.h_nextn, next_h)
            } else {
                let next_h =
                    verification.h_nextn[accepted * hc_dim..(accepted + 1) * hc_dim].to_vec();
                (verification.h_nextn, next_h)
            };
            // Reconstrói o cache MTP dos tokens aceitos com o h do tronco,
            // token a token no plano quando disponível: o estado QSA fica no
            // dispositivo entre rodadas, sem puxar e reenviar o cache a cada
            // catch-up (o lote híbrido continua só no prefill do prompt).
            mtp_cache.truncate(start)?;
            let mut h_inputs = Vec::with_capacity((accepted + 1) * hc_dim);
            h_inputs.extend_from_slice(&pending_h_last);
            h_inputs.extend_from_slice(&h_rows[..accepted * hc_dim]);
            for (index, &token) in batch[..=accepted].iter().enumerate() {
                let row = &h_inputs[index * hc_dim..(index + 1) * hc_dim];
                let _ = model.mtp_forward_token_hybrid(
                    cpu,
                    gpu,
                    token,
                    row,
                    &mut mtp_cache,
                    &mut mtp_workspace,
                )?;
            }
            pending_h_last = accepted_h;

            let mut stopped = false;
            for (index, &token) in drafts[..accepted].iter().enumerate() {
                let row = &logits[index * vocab..(index + 1) * vocab];
                let sampled = match top_logprobs {
                    Some(top) => Some(sampler.sample_with_logprobs(row, &context, top)?),
                    None => None,
                };
                emitted.push(token);
                if top_logprobs.is_some() {
                    context.push(token);
                }
                let keep = sink.emit(token, sampled.as_ref());
                if !keep || emitted.len() >= max_new {
                    // O cache do tronco deve ficar com os emitidos anteriores
                    // ao último token emitido (contrato de Session).
                    let keep_tokens = index + 1;
                    cache.restore_recurrent(&snapshot, start)?;
                    model.forward_tokens_with_h_nextn_hybrid(
                        cpu,
                        gpu,
                        &batch[..keep_tokens],
                        cache,
                        &mut workspace,
                    )?;
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }
            pending_token = bonus;
            pending_logits = bonus_row.to_vec();
        }
        if let Some(data) = session.logits.as_f32_mut() {
            if data.len() == pending_logits.len() {
                data.copy_from_slice(&pending_logits);
            }
        }
        if mtp_stats_enabled() {
            eprintln!(
                "qwen4 mtp: rounds={rounds} drafts={drafts_total} accepted={drafts_accepted}"
            );
        }
        Ok(emitted)
    }
}
