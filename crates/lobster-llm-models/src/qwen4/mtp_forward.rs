//! Forward do bloco MTP (`nextn`) do Qwen4.
//!
//! O bloco recebe o token candidato e o residual HC do passo anterior
//! (`h_nextn`), normaliza ambos, projeta `eh_proj` por fluxo HC e executa
//! atenção QSA + MoE + hyper-connections. A saída é um residual HC
//! (`h_nextn`) para o próximo passo de rascunho e um oculto `[n_embd]` que,
//! multiplicado por `output.weight`, gera os logits do token seguinte.

use lobster_core_backend::Backend;

use crate::error::ModelError;

use super::blocks::AttentionWeights;
use super::hc;
use super::math;
use super::model::Qwen4Model;
use super::mtp_cache::Qwen4MtpCache;
use super::mtp_workspace::Qwen4MtpWorkspace;

/// Resultado de um passo único do bloco MTP.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MtpOutput {
    /// Residual HC `[hc * n_embd]` que alimenta o próximo passo de rascunho.
    pub h_nextn: Vec<f32>,
    /// Oculto `[n_embd]` já passado pela cabeça HC do MTP.
    pub hidden: Vec<f32>,
}

impl Qwen4Model {
    /// Aloca um cache com capacidade própria para o bloco MTP.
    ///
    /// # Errors
    ///
    /// Retorna erro se o modelo não tiver bloco MTP ou se a alocação falhar.
    pub fn mtp_cache(&self, capacity: usize) -> Result<Qwen4MtpCache, ModelError> {
        if self.weights.mtp.is_none() {
            return Err(ModelError::InvalidConfig("modelo sem bloco MTP carregado"));
        }
        Qwen4MtpCache::new(&self.config, capacity)
    }

    /// Como [`mtp_cache`](Self::mtp_cache), com KV quantizado por tensor.
    ///
    /// O caminho híbrido usa `Q4_0`/`Q4_0`, o formato dos buffers residentes
    /// do plano Vulkan.
    ///
    /// # Errors
    ///
    /// Retorna erro se o modelo não tiver bloco MTP ou se a alocação falhar.
    pub fn mtp_cache_with_dtypes(
        &self,
        capacity: usize,
        keys_dtype: crate::KvCacheDtype,
        values_dtype: crate::KvCacheDtype,
    ) -> Result<Qwen4MtpCache, ModelError> {
        if self.weights.mtp.is_none() {
            return Err(ModelError::InvalidConfig("modelo sem bloco MTP carregado"));
        }
        Qwen4MtpCache::new_with_dtypes(&self.config, capacity, keys_dtype, values_dtype)
    }

    /// Aloca um workspace reutilizável para o forward do bloco MTP.
    ///
    /// # Errors
    ///
    /// Retorna erro se o modelo não tiver bloco MTP ou se a alocação falhar.
    pub fn mtp_workspace(&self) -> Result<Qwen4MtpWorkspace, ModelError> {
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or(ModelError::InvalidConfig("modelo sem bloco MTP carregado"))?;
        Qwen4MtpWorkspace::new(&self.config, &mtp.block.ffn)
    }

    /// Executa um passo do bloco MTP sem workspace explícito.
    ///
    /// Devolve o residual HC e o oculto do passo e avança o cache MTP em uma
    /// posição.
    ///
    /// # Errors
    ///
    /// Retorna erro se o modelo não tiver MTP, o token estiver fora do
    /// vocabulário, `h_nextn` tiver dimensão errada, o cache estiver cheio ou
    /// o backend falhar.
    pub fn mtp_forward_token(
        &self,
        backend: &dyn Backend,
        token: u32,
        h_nextn: &[f32],
        cache: &mut Qwen4MtpCache,
    ) -> Result<Qwen4MtpOutput, ModelError> {
        let mut workspace = self.mtp_workspace()?;
        self.mtp_forward_token_with(backend, token, h_nextn, cache, &mut workspace)?;
        Ok(Qwen4MtpOutput {
            h_nextn: workspace.h_nextn().to_vec(),
            hidden: workspace.hidden().to_vec(),
        })
    }

    /// Executa um passo do bloco MTP reaproveitando buffers.
    ///
    /// O resultado fica em [`Qwen4MtpWorkspace::hidden`] e
    /// [`Qwen4MtpWorkspace::h_nextn`]; o cache MTP avança uma posição ao fim.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::mtp_forward_token`].
    pub fn mtp_forward_token_with(
        &self,
        backend: &dyn Backend,
        token: u32,
        h_nextn: &[f32],
        cache: &mut Qwen4MtpCache,
        workspace: &mut Qwen4MtpWorkspace,
    ) -> Result<(), ModelError> {
        let config = &self.config;
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or(ModelError::InvalidConfig("modelo sem bloco MTP carregado"))?;
        let n_embd = config.n_embd;
        let hc = config.hc_count;
        let hc_dim = hc
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        if token as usize >= config.n_vocab {
            return Err(ModelError::TokenOutOfRange {
                token,
                vocab: config.n_vocab,
            });
        }
        if h_nextn.len() != hc_dim {
            return Err(ModelError::InvalidConfig(
                "h_nextn do MTP com dimensão inválida",
            ));
        }
        let position = cache.position();
        let capacity = cache.capacity();
        if position >= capacity {
            return Err(ModelError::ContextLengthExceeded { capacity });
        }
        let epsilon = config.rms_epsilon;
        backend.embedding(
            &self.weights.token_embd,
            token as usize,
            &mut workspace.embedding,
        )?;
        {
            let embedding = workspace
                .embedding
                .as_f32()
                .ok_or(ModelError::InvalidConfig("embedding deve ser F32"))?;
            math::rms_norm_into(embedding, &mtp.enorm, epsilon, &mut workspace.e_norm);
        }
        math::rms_norm_into(h_nextn, &mtp.hnorm, epsilon, &mut workspace.h_norm);
        {
            let eh_cols = 2 * n_embd;
            let eh_input = workspace
                .eh_input
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("entrada do eh_proj deve ser F32"))?;
            for stream in 0..hc {
                let row = &mut eh_input[stream * eh_cols..(stream + 1) * eh_cols];
                row[..n_embd].copy_from_slice(&workspace.e_norm);
                row[n_embd..]
                    .copy_from_slice(&workspace.h_norm[stream * n_embd..(stream + 1) * n_embd]);
            }
        }
        backend.mat_mul(&mtp.eh_proj, &workspace.eh_input, &mut workspace.eh_output)?;
        {
            let output = workspace
                .eh_output
                .as_f32()
                .ok_or(ModelError::InvalidConfig("saída do eh_proj deve ser F32"))?;
            workspace.residual.copy_from_slice(output);
        }
        mtp.block.attn_mix.mix(
            backend,
            &workspace.residual,
            &mut workspace.mixed,
            Some(&mut workspace.inject),
            &mut workspace.hc,
        )?;
        let attended = match &mtp.block.attn {
            AttentionWeights::Qsa(layer) => layer.forward_cached(
                backend,
                &workspace.mixed,
                cache.qsa_mut(),
                position,
                capacity,
                true,
            )?,
            AttentionWeights::Delta(_) => {
                return Err(ModelError::InvalidConfig(
                    "bloco MTP precisa de atenção completa",
                ));
            }
        };
        workspace.block.copy_from_slice(&attended);
        hc::combine(
            &mut workspace.residual,
            &workspace.block,
            &workspace.inject,
            n_embd,
        )?;
        mtp.block.ffn_mix.mix(
            backend,
            &workspace.residual,
            &mut workspace.mixed,
            Some(&mut workspace.inject),
            &mut workspace.hc,
        )?;
        mtp.block.ffn.forward(
            backend,
            &workspace.mixed,
            &mut workspace.block,
            &mut workspace.moe,
        )?;
        hc::combine(
            &mut workspace.residual,
            &workspace.block,
            &workspace.inject,
            n_embd,
        )?;
        mtp.hc_head.mix(
            backend,
            &workspace.residual,
            &mut workspace.hidden,
            None,
            &mut workspace.hc,
        )?;
        cache.advance_by(1)
    }

    /// Executa um passo do bloco MTP no caminho híbrido: `eh_proj`, HC, QSA,
    /// roteador e especialista compartilhado no plano residente do `gpu`;
    /// embedding e especialistas roteados no `cpu`.
    ///
    /// Devolve `true` quando o passo rodou no plano e `false` quando caiu
    /// para o caminho CPU (`gpu` sem plano ou cache MTP fora de q4_0); nesse
    /// caso o estado QSA é trazido do dispositivo antes do passo no CPU. O
    /// resultado fica no workspace e o cache avança uma posição nos dois
    /// caminhos.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::mtp_forward_token_with`].
    pub fn mtp_forward_token_hybrid(
        &self,
        cpu: &dyn Backend,
        gpu: &dyn Backend,
        token: u32,
        h_nextn: &[f32],
        cache: &mut Qwen4MtpCache,
        workspace: &mut Qwen4MtpWorkspace,
    ) -> Result<bool, ModelError> {
        if super::device_forward::mtp_plan::step(self, cpu, gpu, token, h_nextn, cache, workspace)?
        {
            return Ok(true);
        }
        super::device_forward::pull_mtp_state(self, gpu, cache)?;
        self.mtp_forward_token_with(cpu, token, h_nextn, cache, workspace)?;
        Ok(false)
    }

    /// Executa um lote de tokens no bloco MTP pelo caminho híbrido e devolve
    /// os `h_nextn` de cada token.
    ///
    /// Como o prefill em lote do tronco, o lote roda no CPU depois de trazer
    /// o estado QSA do dispositivo; o passo único de rascunho é o caminho
    /// [`mtp_forward_token_hybrid`](Self::mtp_forward_token_hybrid).
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::mtp_forward_tokens`].
    pub fn mtp_forward_tokens_hybrid(
        &self,
        cpu: &dyn Backend,
        gpu: &dyn Backend,
        tokens: &[u32],
        h_nextn_rows: &[f32],
        cache: &mut Qwen4MtpCache,
    ) -> Result<Vec<f32>, ModelError> {
        super::device_forward::pull_mtp_state(self, gpu, cache)?;
        self.mtp_forward_tokens(cpu, tokens, h_nextn_rows, cache)
    }
}
