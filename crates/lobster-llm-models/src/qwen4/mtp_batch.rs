//! Forward em lote do bloco MTP (`nextn`) do Qwen4.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;
use crate::moe::MoeBatchScratch;

use super::blocks::AttentionWeights;
use super::hc::{self, HcBatchScratch};
use super::math;
use super::model::Qwen4Model;
use super::mtp_cache::Qwen4MtpCache;

impl Qwen4Model {
    /// Executa um lote de tokens no bloco MTP e devolve os `h_nextn` de cada
    /// token (`n_tokens * hc * n_embd`, na ordem de entrada).
    ///
    /// Usado para preencher o cache MTP durante o prefill, pareando cada token
    /// com o `h_nextn` do tronco na posição anterior. O lote é processado com
    /// as operações em lote (`mat_mul`, HC e MoE) e avança o cache MTP por
    /// `tokens.len()` posições.
    ///
    /// # Errors
    ///
    /// Retorna erro para lote vazio, token fora do vocabulário, `h_nextn_rows`
    /// com tamanho divergente, capacidade insuficiente ou erro do backend.
    pub fn mtp_forward_tokens(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        h_nextn_rows: &[f32],
        cache: &mut Qwen4MtpCache,
    ) -> Result<Vec<f32>, ModelError> {
        let config = &self.config;
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or(ModelError::InvalidConfig("modelo sem bloco MTP carregado"))?;
        let n = tokens.len();
        if n == 0 {
            return Err(ModelError::InvalidConfig("lote MTP vazio"));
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
        let hc = config.hc_count;
        let hc_dim = hc
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        let expected_rows = n
            .checked_mul(hc_dim)
            .ok_or(ModelError::InvalidConfig("lote MTP excede usize"))?;
        if h_nextn_rows.len() != expected_rows {
            return Err(ModelError::InvalidConfig(
                "h_nextn do lote MTP com dimensão inválida",
            ));
        }
        let position0 = cache.position();
        let capacity = cache.capacity();
        let end = position0.checked_add(n).ok_or(ModelError::InvalidConfig(
            "posição do cache MTP excede usize",
        ))?;
        if end > capacity {
            return Err(ModelError::ContextLengthExceeded { capacity });
        }
        let epsilon = config.rms_epsilon;
        let mut embedding = Tensor::zeros_f32(Shape::new(vec![n, n_embd]))?;
        backend.embedding_batch(&self.weights.token_embd, tokens, &mut embedding)?;
        let mut e_norm = Tensor::zeros_f32(Shape::new(vec![n, n_embd]))?;
        let mut h_norm = Tensor::zeros_f32(Shape::new(vec![n, hc_dim]))?;
        {
            let embedding_data = embedding
                .as_f32()
                .ok_or(ModelError::InvalidConfig("embedding deve ser F32"))?;
            let e_norm_data = e_norm
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("e_norm deve ser F32"))?;
            let h_norm_data = h_norm
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("h_norm deve ser F32"))?;
            for token in 0..n {
                let row = &embedding_data[token * n_embd..(token + 1) * n_embd];
                math::rms_norm_into(
                    row,
                    &mtp.enorm,
                    epsilon,
                    &mut e_norm_data[token * n_embd..(token + 1) * n_embd],
                );
                let h_row = &h_nextn_rows[token * hc_dim..(token + 1) * hc_dim];
                math::rms_norm_into(
                    h_row,
                    &mtp.hnorm,
                    epsilon,
                    &mut h_norm_data[token * hc_dim..(token + 1) * hc_dim],
                );
            }
        }
        let eh_cols = 2 * n_embd;
        let total_rows = n
            .checked_mul(hc)
            .ok_or(ModelError::InvalidConfig("lote MTP excede usize"))?;
        let mut eh_input = Tensor::zeros_f32(Shape::new(vec![total_rows, eh_cols]))?;
        let mut eh_output = Tensor::zeros_f32(Shape::new(vec![total_rows, n_embd]))?;
        {
            let e_data = e_norm
                .as_f32()
                .ok_or(ModelError::InvalidConfig("e_norm deve ser F32"))?;
            let h_data = h_norm
                .as_f32()
                .ok_or(ModelError::InvalidConfig("h_norm deve ser F32"))?;
            let input = eh_input
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("entrada do eh_proj deve ser F32"))?;
            for token in 0..n {
                let e_row = &e_data[token * n_embd..(token + 1) * n_embd];
                let h_row = &h_data[token * hc_dim..(token + 1) * hc_dim];
                for stream in 0..hc {
                    let row_index = token * hc + stream;
                    let row = &mut input[row_index * eh_cols..(row_index + 1) * eh_cols];
                    row[..n_embd].copy_from_slice(e_row);
                    row[n_embd..].copy_from_slice(&h_row[stream * n_embd..(stream + 1) * n_embd]);
                }
            }
        }
        backend.mat_mul(&mtp.eh_proj, &eh_input, &mut eh_output)?;
        let mut residual = Tensor::zeros_f32(Shape::new(vec![n, hc_dim]))?;
        {
            let output = eh_output
                .as_f32()
                .ok_or(ModelError::InvalidConfig("saída do eh_proj deve ser F32"))?;
            residual
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("residual deve ser F32"))?
                .copy_from_slice(output);
        }
        let mut mixed = Tensor::zeros_f32(Shape::new(vec![n, n_embd]))?;
        let mut inject = Tensor::zeros_f32(Shape::new(vec![n, hc]))?;
        let mut block = Tensor::zeros_f32(Shape::new(vec![n, n_embd]))?;
        let mut hc_scratch = HcBatchScratch::new(n_embd, hc, config.hc_low_rank, n)?;
        mtp.block.attn_mix.mix_batch(
            backend,
            &residual,
            &mut mixed,
            Some(&mut inject),
            &mut hc_scratch,
        )?;
        let attended = {
            let input = mixed
                .as_f32()
                .ok_or(ModelError::InvalidConfig("entrada de atenção deve ser F32"))?;
            match &mtp.block.attn {
                AttentionWeights::Qsa(layer) => layer.forward_batch_cached(
                    backend,
                    input,
                    cache.qsa_mut(),
                    position0,
                    capacity,
                    true,
                )?,
                AttentionWeights::Delta(_) => {
                    return Err(ModelError::InvalidConfig(
                        "bloco MTP precisa de atenção completa",
                    ));
                }
            }
        };
        block
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("saída de atenção deve ser F32"))?
            .copy_from_slice(&attended);
        hc::combine_batch(&mut residual, &block, &inject, n_embd)?;
        mtp.block.ffn_mix.mix_batch(
            backend,
            &residual,
            &mut mixed,
            Some(&mut inject),
            &mut hc_scratch,
        )?;
        let mut moe_scratch = MoeBatchScratch::new(&mtp.block.ffn, n)?;
        mtp.block
            .ffn
            .forward_batch(backend, &mixed, &mut block, &mut moe_scratch)?;
        hc::combine_batch(&mut residual, &block, &inject, n_embd)?;
        let mut hidden = Tensor::zeros_f32(Shape::new(vec![n, n_embd]))?;
        mtp.hc_head
            .mix_batch(backend, &residual, &mut hidden, None, &mut hc_scratch)?;
        cache.advance_by(n)?;
        let data = residual
            .as_f32()
            .ok_or(ModelError::InvalidConfig("residual deve ser F32"))?;
        Ok(data.to_vec())
    }
}
