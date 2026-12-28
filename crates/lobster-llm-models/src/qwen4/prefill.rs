//! Prefill em lote do tronco Qwen4.
//!
//! Cada chunk de tokens atravessa o tronco inteiro com as operações em lote:
//! embedding e projeções com `mat_mul`, hyper-connections em lote, atenção
//! (QSA ou delta net) em lote, MoE com tokens agrupados por especialista e a
//! cabeça HC final. O cache não avança aqui: o chamador avança pelo tamanho do
//! chunk depois que o tronco inteiro terminou.

use std::sync::OnceLock;

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;
use crate::moe::MoeBatchScratch;

use super::blocks::AttentionWeights;
use super::cache::Qwen4Cache;
use super::hc::{self, HcBatchScratch};
use super::model::Qwen4Model;
use super::profile::{self, Section, Timer};

/// Quantidade padrão de tokens processados por chunk no prefill.
///
/// O chunk maior amortiza a leitura dos pesos (sobretudo os especialistas
/// MoE) por mais tokens e aumenta a reutilização por especialista; 128 tokens
/// mediram ~31 tok/s no prompt 128 contra ~22 tok/s com 32, com poucos MB a
/// mais de buffers temporários. `LOBSTER_QWEN4_PREFILL_CHUNK` sobrescreve o
/// valor para medição A/B (mínimo 1).
const DEFAULT_CHUNK: usize = 128;

/// Tamanho do chunk de prefill configurado no ambiente.
pub(super) fn prefill_chunk() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        std::env::var("LOBSTER_QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(DEFAULT_CHUNK)
    })
}

/// Saída de um chunk do prefill: oculto pós-cabeça e, opcionalmente, o
/// residual HC (`h_nextn`) de cada token antes da cabeça final.
pub(super) struct BatchTrunkOutput {
    pub(super) hidden: Vec<f32>,
    pub(super) h_nextn: Option<Vec<f32>>,
}

impl Qwen4Model {
    /// Executa um chunk de `tokens` (não vazio) pelo tronco completo.
    ///
    /// Devolve os estados ocultos dos `tokens.len()` tokens, em ordem
    /// (`tokens.len() * n_embd` valores), gravando no cache as posições
    /// `cache.len() .. cache.len() + tokens.len()` sem avançar `cache.len()`.
    /// Equivale a repetir o passo por token, com diferenças de arredondamento
    /// da ordem de soma dos `mat_mul` em lote.
    ///
    /// # Errors
    ///
    /// Retorna [`ModelError::TokenOutOfRange`], [`ModelError::ContextLengthExceeded`],
    /// [`ModelError::CacheMismatch`] ou erro de backend.
    pub(super) fn step_batch(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut Qwen4Cache,
        collect_h_nextn: bool,
    ) -> Result<BatchTrunkOutput, ModelError> {
        let config = &self.config;
        let n = tokens.len();
        if n == 0 {
            return Err(ModelError::InvalidConfig("lote de tokens vazio"));
        }
        for &token in tokens {
            if token as usize >= config.n_vocab {
                return Err(ModelError::TokenOutOfRange {
                    token,
                    vocab: config.n_vocab,
                });
            }
        }
        let n_embd = config.n_embd;
        let hc_count = config.hc_count;
        let hc_dim = hc_count
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        let embed_timer = Timer::start(Section::Embed);
        let mut embedding = Tensor::zeros_f32(Shape::new(vec![n, n_embd]))?;
        backend.embedding_batch(&self.weights.token_embd, tokens, &mut embedding)?;
        drop(embed_timer);
        // O residual começa como `hc` cópias idênticas do embedding de cada token.
        let mut residual = Tensor::zeros_f32(Shape::new(vec![n, hc_dim]))?;
        {
            let embedded = embedding
                .as_f32()
                .ok_or(ModelError::InvalidConfig("embedding deve ser F32"))?;
            let residual_data = residual
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("residual deve ser F32"))?;
            for token in 0..n {
                let row = &embedded[token * n_embd..(token + 1) * n_embd];
                for stream in 0..hc_count {
                    let start = token * hc_dim + stream * n_embd;
                    residual_data[start..start + n_embd].copy_from_slice(row);
                }
            }
        }
        let mut mixed = Tensor::zeros_f32(Shape::new(vec![n, n_embd]))?;
        let mut inject = Tensor::zeros_f32(Shape::new(vec![n, hc_count]))?;
        let mut block = Tensor::zeros_f32(Shape::new(vec![n, n_embd]))?;
        let mut hc_scratch = HcBatchScratch::new(n_embd, hc_count, config.hc_low_rank, n)?;
        let mut moe_scratch: Option<MoeBatchScratch> = None;
        for (index, trunk) in self.weights.blocks.iter().enumerate() {
            if let Some(ple) = &self.weights.ple {
                if ple.layer() == index {
                    let timer = Timer::start(Section::Ple);
                    let hidden = residual
                        .as_f32()
                        .ok_or(ModelError::InvalidConfig("residual deve ser F32"))?;
                    let updated = ple.forward_batch(backend, hidden, tokens, cache)?;
                    drop(timer);
                    residual
                        .as_f32_mut()
                        .ok_or(ModelError::InvalidConfig("residual deve ser F32"))?
                        .copy_from_slice(&updated);
                }
            }
            let timer = Timer::start(Section::Mix);
            trunk.attn_mix.mix_batch(
                backend,
                &residual,
                &mut mixed,
                Some(&mut inject),
                &mut hc_scratch,
            )?;
            drop(timer);
            let timer = Timer::start(Section::Attn);
            let attended = {
                let input = mixed
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("entrada de atenção deve ser F32"))?;
                match &trunk.attn {
                    AttentionWeights::Qsa(layer) => layer.forward_batch(backend, input, cache)?,
                    AttentionWeights::Delta(layer) => layer.forward_batch(backend, input, cache)?,
                }
            };
            drop(timer);
            block
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("saída de atenção deve ser F32"))?
                .copy_from_slice(&attended);
            hc::combine_batch(&mut residual, &block, &inject, n_embd)?;
            let timer = Timer::start(Section::Mix);
            trunk.ffn_mix.mix_batch(
                backend,
                &residual,
                &mut mixed,
                Some(&mut inject),
                &mut hc_scratch,
            )?;
            drop(timer);
            let timer = Timer::start(Section::Moe);
            if moe_scratch
                .as_ref()
                .is_none_or(|scratch| !scratch.matches(&trunk.ffn, n))
            {
                moe_scratch = Some(MoeBatchScratch::new(&trunk.ffn, n)?);
            }
            let scratch = moe_scratch
                .as_mut()
                .ok_or(ModelError::InvalidConfig("workspace MoE ausente"))?;
            trunk
                .ffn
                .forward_batch(backend, &mixed, &mut block, scratch)?;
            drop(timer);
            hc::combine_batch(&mut residual, &block, &inject, n_embd)?;
        }
        let timer = Timer::start(Section::Head);
        let mut hidden = Tensor::zeros_f32(Shape::new(vec![n, n_embd]))?;
        self.weights
            .head
            .mix_batch(backend, &residual, &mut hidden, None, &mut hc_scratch)?;
        drop(timer);
        profile::finish_batch(n);
        let h_nextn = if collect_h_nextn {
            Some(
                residual
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("residual deve ser F32"))?
                    .to_vec(),
            )
        } else {
            None
        };
        let data = hidden
            .as_f32()
            .ok_or(ModelError::InvalidConfig("estado oculto deve ser F32"))?;
        Ok(BatchTrunkOutput {
            hidden: data.to_vec(),
            h_nextn,
        })
    }
}
