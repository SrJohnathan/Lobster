//! Forward do tronco Qwen4: PLE → HC mix → atenção → HC combine → HC mix →
//! MoE → HC combine, repetido por camada, e a cabeça HC final.
//!
//! A ordem segue o `build_qwen4exp` do llama.cpp. Nenhuma camada avança o
//! cache; este módulo avança uma posição por token depois do tronco inteiro,
//! porque o PLE e o delta net dependem da posição corrente.

use lobster_core_backend::Backend;

use crate::error::ModelError;

use super::blocks::AttentionWeights;
use super::hc;
use super::model::Qwen4Model;
use super::profile::{self, Section, Timer};
use super::workspace::Qwen4Workspace;

/// Saída do tronco em lote para todos os tokens: oculto pós-cabeça e o
/// residual HC (`h_nextn`) antes da cabeça final.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ForwardOutput {
    /// Estados ocultos `[n_tokens, n_embd]` em ordem de entrada.
    pub hidden: Vec<f32>,
    /// Residuais HC `[n_tokens, hc * n_embd]` em ordem de entrada.
    pub h_nextn: Vec<f32>,
}

impl Qwen4Model {
    /// Executa um token pelo tronco completo e devolve o estado oculto `[n_embd]`.
    ///
    /// Aloca um workspace novo a cada chamada; no prefill em lote prefira
    /// [`Self::forward_tokens`] ou um workspace próprio com
    /// [`Self::forward_token_with`]. O cache não avança sozinho: o token é
    /// gravado na posição `cache.len()`.
    ///
    /// # Errors
    ///
    /// Retorna [`ModelError::TokenOutOfRange`], [`ModelError::CacheMismatch`],
    /// erro de backend ou configuração incompatível.
    pub fn forward_token(
        &self,
        backend: &dyn Backend,
        token: u32,
        cache: &mut super::cache::Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        let mut workspace = self.workspace()?;
        self.forward_token_with(backend, token, cache, &mut workspace)?;
        Ok(workspace.hidden().to_vec())
    }

    /// Executa um token pelo tronco usando um workspace já alocado.
    ///
    /// O resultado fica em [`Qwen4Workspace::hidden`]; o cache não avança
    /// sozinho (o chamador decide quando avançar).
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::forward_token`], mais erro de
    /// workspace incompatível.
    pub fn forward_token_with(
        &self,
        backend: &dyn Backend,
        token: u32,
        cache: &mut super::cache::Qwen4Cache,
        workspace: &mut Qwen4Workspace,
    ) -> Result<(), ModelError> {
        self.check_workspace(workspace)?;
        self.step(backend, None, token, cache, workspace)
    }

    /// Executa um lote de tokens e devolve o estado oculto de todos eles
    /// (`n_tokens * n_embd`, na ordem de entrada).
    ///
    /// O lote é processado em chunks de até `LOBSTER_QWEN4_PREFILL_CHUNK`
    /// tokens (padrão 128) com as operações em lote (`mat_mul`); tokens
    /// restantes isolados usam o caminho por token. O cache avança ao fim de
    /// cada chunk/token, como o decode incremental. Um erro no meio do lote
    /// deixa o cache com os tokens já processados; use
    /// [`super::Qwen4Cache::reset`] antes de recomeçar.
    ///
    /// # Errors
    ///
    /// Retorna erro de lote vazio, capacidade insuficiente para todo o lote,
    /// token fora do vocabulário, erro de backend ou cache incompatível.
    pub fn forward_tokens(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut super::cache::Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig("lote de tokens vazio"));
        }
        let mut workspace = self.workspace()?;
        self.forward_tokens_with(backend, tokens, cache, &mut workspace)
    }

    /// Executa um lote de tokens com um workspace próprio.
    ///
    /// Valida a capacidade para o lote inteiro antes de processar, para que um
    /// lote grande falhe sem consumir o cache.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::forward_tokens`].
    pub fn forward_tokens_with(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut super::cache::Qwen4Cache,
        workspace: &mut Qwen4Workspace,
    ) -> Result<Vec<f32>, ModelError> {
        let (hidden, _) =
            self.forward_tokens_collect(backend, None, tokens, cache, workspace, false)?;
        Ok(hidden)
    }

    /// Executa um lote com o caminho híbrido: `cpu` roda o tronco (PLE, HC,
    /// MoE e QSA) e `gpu` roda as camadas delta net pelo plano residente
    /// (F2: projeções, `mix`/`combine` e recorrência) e a cabeça final.
    ///
    /// O passo por token (decode) usa o plano no `gpu`; o lote com mais de um
    /// token (prefill) segue inteiro no `cpu`. O cache avança pelo tamanho do
    /// lote, como em [`Self::forward_tokens`].
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::forward_tokens`].
    pub fn forward_tokens_hybrid(
        &self,
        cpu: &dyn Backend,
        gpu: &dyn Backend,
        tokens: &[u32],
        cache: &mut super::cache::Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        let mut workspace = self.workspace()?;
        let (hidden, _) =
            self.forward_tokens_collect(cpu, Some(gpu), tokens, cache, &mut workspace, false)?;
        Ok(hidden)
    }

    /// Executa um lote pelo caminho híbrido com workspace próprio e devolve o
    /// oculto e o `h_nextn` de cada token.
    ///
    /// É a verificação do laço especulativo MTP no caminho híbrido: passo
    /// único pelo plano no `gpu`, lote no `cpu` depois de trazer o estado do
    /// dispositivo (ver [`Self::forward_tokens_hybrid`]).
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::forward_tokens_hybrid`].
    pub fn forward_tokens_with_h_nextn_hybrid(
        &self,
        cpu: &dyn Backend,
        gpu: &dyn Backend,
        tokens: &[u32],
        cache: &mut super::cache::Qwen4Cache,
        workspace: &mut Qwen4Workspace,
    ) -> Result<Qwen4ForwardOutput, ModelError> {
        let (hidden, h_nextn) =
            self.forward_tokens_collect(cpu, Some(gpu), tokens, cache, workspace, true)?;
        let h_nextn = h_nextn.ok_or(ModelError::InvalidConfig("h_nextn do lote ausente"))?;
        Ok(Qwen4ForwardOutput { hidden, h_nextn })
    }

    /// Executa um lote de tokens e devolve o oculto e o `h_nextn` de cada um.
    ///
    /// Equivale a [`Self::forward_tokens`] quando só o oculto é usado; o
    /// `h_nextn` é o residual HC antes da cabeça final, consumido pelo bloco
    /// MTP. O cache avança pelo tamanho do lote.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::forward_tokens`].
    pub fn forward_tokens_with_h_nextn(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut super::cache::Qwen4Cache,
    ) -> Result<Qwen4ForwardOutput, ModelError> {
        let mut workspace = self.workspace()?;
        self.forward_tokens_with_h_nextn_with(backend, tokens, cache, &mut workspace)
    }

    /// Executa um lote de tokens com workspace próprio e devolve oculto e
    /// `h_nextn` de cada token.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::forward_tokens_with`].
    pub fn forward_tokens_with_h_nextn_with(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut super::cache::Qwen4Cache,
        workspace: &mut Qwen4Workspace,
    ) -> Result<Qwen4ForwardOutput, ModelError> {
        let (hidden, h_nextn) =
            self.forward_tokens_collect(backend, None, tokens, cache, workspace, true)?;
        let h_nextn = h_nextn.ok_or(ModelError::InvalidConfig("h_nextn do lote ausente"))?;
        Ok(Qwen4ForwardOutput { hidden, h_nextn })
    }

    // Executa o lote em chunks e coleta opcionalmente o residual HC por token.
    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_collect(
        &self,
        backend: &dyn Backend,
        gpu: Option<&dyn Backend>,
        tokens: &[u32],
        cache: &mut super::cache::Qwen4Cache,
        workspace: &mut Qwen4Workspace,
        collect_h_nextn: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig("lote de tokens vazio"));
        }
        self.check_workspace(workspace)?;
        let capacity = cache.capacity();
        let end = cache
            .len()
            .checked_add(tokens.len())
            .filter(|&end| end <= capacity)
            .ok_or(ModelError::ContextLengthExceeded { capacity })?;
        let chunk = self.prefill_chunk;
        let n_embd = self.config().n_embd;
        let mut outputs = Vec::with_capacity(tokens.len() * n_embd);
        let mut residuals = if collect_h_nextn {
            Some(Vec::with_capacity(tokens.len() * workspace.h_nextn().len()))
        } else {
            None
        };
        for part in tokens.chunks(chunk) {
            if part.len() == 1 {
                self.step(backend, gpu, part[0], cache, workspace)?;
                outputs.extend_from_slice(workspace.hidden());
                if let Some(residuals) = residuals.as_mut() {
                    residuals.extend_from_slice(workspace.h_nextn());
                }
                cache.advance()?;
            } else {
                // No híbrido, o lote com `h_nextn` (verificação especulativa
                // e prefill do MTP) tenta primeiro o plano em lote (uma
                // submissão por camada); fora das condições dele — e no
                // prefill comum, que segue bit a bit no CPU — roda no CPU e
                // lê o estado recorrente do host, trazendo-o do dispositivo
                // antes se o último passo foi no plano.
                if collect_h_nextn {
                    if let Some(gpu) = gpu {
                        if let Some(out) = super::device_forward::step_batch_plan(
                            self, backend, gpu, part, cache, workspace,
                        )? {
                            outputs.extend_from_slice(&out.hidden);
                            if let Some(residuals) = residuals.as_mut() {
                                residuals.extend_from_slice(&out.h_nextn);
                            }
                            cache.advance_by(part.len())?;
                            continue;
                        }
                    }
                }
                if let Some(gpu) = gpu {
                    super::device_forward::pull_device_state(self, gpu, cache)?;
                } else if !cache.device_state_host_valid() {
                    return Err(ModelError::InvalidConfig(
                        "estado recorrente só existe no dispositivo; use o caminho híbrido",
                    ));
                }
                let out = self.step_batch(backend, part, cache, collect_h_nextn)?;
                outputs.extend_from_slice(&out.hidden);
                if let Some(residuals) = residuals.as_mut() {
                    let h_nextn = out
                        .h_nextn
                        .ok_or(ModelError::InvalidConfig("h_nextn do lote ausente"))?;
                    residuals.extend_from_slice(&h_nextn);
                }
                cache.advance_by(part.len())?;
            }
        }
        debug_assert_eq!(cache.len(), end);
        Ok((outputs, residuals))
    }

    /// Calcula os logits `[n_vocab]` do estado oculto de um token.
    ///
    /// Equivale a [`Self::logits`] sobre o resultado de [`Self::forward_token`].
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::logits`].
    pub fn next_logits(
        &self,
        backend: &dyn Backend,
        token: u32,
        cache: &mut super::cache::Qwen4Cache,
    ) -> Result<Vec<f32>, ModelError> {
        let hidden = self.forward_token(backend, token, cache)?;
        self.logits(backend, &hidden)
    }

    /// Aloca um workspace reutilizável para vários forwards deste modelo.
    ///
    /// Reaproveitar o workspace evita alocar os buffers e os workspaces MoE a
    /// cada token no prefill.
    ///
    /// # Errors
    ///
    /// Retorna erro de alocação de tensor ou dimensão inválida.
    pub fn workspace(&self) -> Result<Qwen4Workspace, ModelError> {
        Qwen4Workspace::new(
            &self.config,
            self.weights.blocks.iter().map(|block| &block.ffn),
        )
    }

    // Confere se o workspace veio deste modelo (mesma contagem de camadas).
    fn check_workspace(&self, workspace: &Qwen4Workspace) -> Result<(), ModelError> {
        if workspace.moe.len() != self.config.n_layers {
            return Err(ModelError::InvalidConfig(
                "workspace Qwen4 incompatível com o modelo",
            ));
        }
        Ok(())
    }

    // Executa um token: embedding, blocos do tronco e cabeça HC final.
    // `gpu`, quando presente, roda os densos grandes da delta net (híbrido).
    fn step(
        &self,
        backend: &dyn Backend,
        gpu: Option<&dyn Backend>,
        token: u32,
        cache: &mut super::cache::Qwen4Cache,
        workspace: &mut Qwen4Workspace,
    ) -> Result<(), ModelError> {
        let config = &self.config;
        let n_embd = config.n_embd;
        if token as usize >= config.n_vocab {
            return Err(ModelError::TokenOutOfRange {
                token,
                vocab: config.n_vocab,
            });
        }
        if let Some(gpu) = gpu {
            if super::device_forward::step_plan(self, backend, gpu, token, cache, workspace)? {
                profile::finish_token();
                return Ok(());
            }
            // Caminho F1: a atenção delta net roda no CPU e lê o host.
            super::device_forward::pull_device_state(self, gpu, cache)?;
        } else if !cache.device_state_host_valid() {
            return Err(ModelError::InvalidConfig(
                "estado recorrente só existe no dispositivo; use o caminho híbrido",
            ));
        }
        let _embed = Timer::start(Section::Embed);
        backend.embedding(
            &self.weights.token_embd,
            token as usize,
            &mut workspace.embedding,
        )?;
        drop(_embed);
        let embedding = workspace
            .embedding
            .as_f32()
            .ok_or(ModelError::InvalidConfig("embedding deve ser F32"))?;
        // O residual começa como `hc` cópias idênticas do embedding.
        workspace.residual.clear();
        for _ in 0..config.hc_count {
            workspace.residual.extend_from_slice(embedding);
        }
        for (index, block) in self.weights.blocks.iter().enumerate() {
            if let Some(ple) = &self.weights.ple {
                if ple.layer() == index {
                    let timer = Timer::start(Section::Ple);
                    workspace.residual =
                        ple.forward_token(backend, &workspace.residual, token, cache)?;
                    drop(timer);
                }
            }
            let timer = Timer::start(Section::Mix);
            block.attn_mix.mix(
                backend,
                &workspace.residual,
                &mut workspace.mixed,
                Some(&mut workspace.inject),
                &mut workspace.hc,
            )?;
            drop(timer);
            let timer = Timer::start(Section::Attn);
            workspace.block = match &block.attn {
                AttentionWeights::Qsa(layer) => {
                    layer.forward_token(backend, &workspace.mixed, cache)?
                }
                AttentionWeights::Delta(layer) => {
                    layer.forward_token_with_gpu(backend, gpu, &workspace.mixed, cache)?
                }
            };
            drop(timer);
            hc::combine(
                &mut workspace.residual,
                &workspace.block,
                &workspace.inject,
                n_embd,
            )?;
            let timer = Timer::start(Section::Mix);
            block.ffn_mix.mix(
                backend,
                &workspace.residual,
                &mut workspace.mixed,
                Some(&mut workspace.inject),
                &mut workspace.hc,
            )?;
            drop(timer);
            let timer = Timer::start(Section::Moe);
            block.ffn.forward(
                backend,
                &workspace.mixed,
                &mut workspace.block,
                &mut workspace.moe[index],
            )?;
            drop(timer);
            hc::combine(
                &mut workspace.residual,
                &workspace.block,
                &workspace.inject,
                n_embd,
            )?;
        }
        let timer = Timer::start(Section::Head);
        self.weights.head.mix(
            backend,
            &workspace.residual,
            &mut workspace.hidden,
            None,
            &mut workspace.hc,
        )?;
        drop(timer);
        profile::finish_token();
        Ok(())
    }
}
