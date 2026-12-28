//! Diagnóstico opt-in da paridade lote × token no Qwen4 real, camada a camada.
//!
//! Requer `LOBSTER_QWEN4_SHARD1`; execute com
//! `LOBSTER_QWEN4_SHARD1=<shard1> cargo test -p lobster-llm-models --release --lib paridade_real -- --ignored --nocapture`.

use std::path::PathBuf;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufSet;

use super::super::blocks::AttentionWeights;
use super::super::hc::{self, HcBatchScratch, HcScratch};
use super::super::{Qwen4Cache, Qwen4Model};
use crate::moe::{MoeBatchScratch, MoeScratch};

fn shard1_path() -> PathBuf {
    std::env::var_os("LOBSTER_QWEN4_SHARD1")
        .map(PathBuf::from)
        .expect("defina LOBSTER_QWEN4_SHARD1 com o primeiro shard")
}

// Compara os valores em lote contra os por token e devolve a diferença
// máxima absoluta.
fn check(label: &str, batch: &[f32], single: &[f32]) -> f32 {
    assert_eq!(batch.len(), single.len(), "{label}: tamanho");
    let mut max_abs = 0.0f32;
    for (a, b) in batch.iter().zip(single) {
        max_abs = max_abs.max((a - b).abs());
    }
    println!("{label}: max_abs={max_abs:.3e}");
    max_abs
}

// Converte uma matriz `[n, cols]` F32 em tensor.
fn matrix(data: &[f32], n: usize, cols: usize) -> Tensor {
    Tensor::from_f32(Shape::new(vec![n, cols]), data.to_vec()).expect("tensor")
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1)"]
fn diagnostica_paridade_por_camada() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let backend = CpuBackend::with_threads(4).expect("backend");
    let tokens = [3u32, 17, 42, 99];
    let n = tokens.len();
    let n_embd = config.n_embd;
    let hc = config.hc_count;
    let hc_dim = hc * n_embd;
    let low_rank = config.hc_low_rank;

    // Embedding: lote contra token.
    let mut emb = Tensor::zeros_f32(Shape::new(vec![n, n_embd])).expect("embedding");
    backend
        .embedding_batch(&model.weights.token_embd, &tokens, &mut emb)
        .expect("embedding lote");
    let emb_batch = emb.as_f32().expect("embedding F32").to_vec();
    let mut emb_single = vec![0.0f32; n * n_embd];
    for (t, &token) in tokens.iter().enumerate() {
        let mut row = Tensor::zeros_f32(Shape::new(vec![n_embd])).expect("linha");
        backend
            .embedding(&model.weights.token_embd, token as usize, &mut row)
            .expect("embedding token");
        emb_single[t * n_embd..(t + 1) * n_embd].copy_from_slice(row.as_f32().expect("F32"));
    }
    check("embedding", &emb_batch, &emb_single);

    // Residual inicial: `hc` cópias do embedding por token.
    let mut residual_b = Vec::with_capacity(n * hc_dim);
    for t in 0..n {
        let row = &emb_batch[t * n_embd..(t + 1) * n_embd];
        for _ in 0..hc {
            residual_b.extend_from_slice(row);
        }
    }
    let mut residual_s = residual_b.clone();
    let mut hc_s = HcScratch::new(n_embd, hc, low_rank).expect("hc scratch");
    let mut hc_b = HcBatchScratch::new(n_embd, hc, low_rank, n).expect("hc batch scratch");

    for (li, block) in model.weights.blocks.iter().enumerate() {
        let verbose = li < 2;
        let report = |label: &str, b: &[f32], s: &[f32]| {
            let diff = check(&format!("L{li} {label}"), b, s);
            if !verbose && diff > 1e-3 {
                println!("L{li} {label}: divergência acima de 1e-3");
            }
            diff
        };

        // PLE (camada 1).
        if let Some(ple) = &model.weights.ple {
            if ple.layer() == li {
                let hidden = matrix(&residual_b, n, hc_dim);
                let mut cb = Qwen4Cache::new(&config, 8).expect("cache");
                let upd = ple
                    .forward_batch(&backend, hidden.as_f32().expect("F32"), &tokens, &mut cb)
                    .expect("ple lote");
                let mut cs = Qwen4Cache::new(&config, 8).expect("cache");
                let mut us = Vec::with_capacity(n * hc_dim);
                for t in 0..n {
                    let row = &residual_s[t * hc_dim..(t + 1) * hc_dim];
                    us.extend_from_slice(
                        &ple.forward_token(&backend, row, tokens[t], &mut cs)
                            .expect("ple token"),
                    );
                    cs.advance().expect("avançar");
                }
                report("ple", &upd, &us);
                residual_b = upd;
                residual_s = us;
            }
        }

        // Mix antes da atenção.
        let res_t = matrix(&residual_b, n, hc_dim);
        let mut mixed_b = Tensor::zeros_f32(Shape::new(vec![n, n_embd])).expect("mixed");
        let mut inject_b = Tensor::zeros_f32(Shape::new(vec![n, hc])).expect("inject");
        block
            .attn_mix
            .mix_batch(
                &backend,
                &res_t,
                &mut mixed_b,
                Some(&mut inject_b),
                &mut hc_b,
            )
            .expect("mix lote");
        let mut mixed_s = vec![0.0f32; n * n_embd];
        let mut inject_s = vec![0.0f32; n * hc];
        for t in 0..n {
            block
                .attn_mix
                .mix(
                    &backend,
                    &residual_s[t * hc_dim..(t + 1) * hc_dim],
                    &mut mixed_s[t * n_embd..(t + 1) * n_embd],
                    Some(&mut inject_s[t * hc..(t + 1) * hc]),
                    &mut hc_s,
                )
                .expect("mix token");
        }
        let mixed_b_data = mixed_b.as_f32().expect("F32").to_vec();
        report("attn mix", &mixed_b_data, &mixed_s);
        report("attn inject", inject_b.as_f32().expect("F32"), &inject_s);

        // Atenção.
        let mut cb = Qwen4Cache::new(&config, 8).expect("cache");
        let att_b = match &block.attn {
            AttentionWeights::Qsa(layer) => layer
                .forward_batch(&backend, &mixed_b_data, &mut cb)
                .expect("qsa lote"),
            AttentionWeights::Delta(layer) => layer
                .forward_batch(&backend, &mixed_b_data, &mut cb)
                .expect("delta lote"),
        };
        let mut cs = Qwen4Cache::new(&config, 8).expect("cache");
        let mut att_s = Vec::with_capacity(n * n_embd);
        for t in 0..n {
            let row = &mixed_s[t * n_embd..(t + 1) * n_embd];
            let out = match &block.attn {
                AttentionWeights::Qsa(layer) => layer
                    .forward_token(&backend, row, &mut cs)
                    .expect("qsa token"),
                AttentionWeights::Delta(layer) => layer
                    .forward_token(&backend, row, &mut cs)
                    .expect("delta token"),
            };
            att_s.extend_from_slice(&out);
            cs.advance().expect("avançar");
        }
        report("attn", &att_b, &att_s);

        // Combine da atenção.
        let block_b = matrix(&att_b, n, n_embd);
        let mut res_t = matrix(&residual_b, n, hc_dim);
        hc::combine_batch(&mut res_t, &block_b, &inject_b, n_embd).expect("combine lote");
        residual_b = res_t.as_f32().expect("F32").to_vec();
        for t in 0..n {
            hc::combine(
                &mut residual_s[t * hc_dim..(t + 1) * hc_dim],
                &att_s[t * n_embd..(t + 1) * n_embd],
                &inject_s[t * hc..(t + 1) * hc],
                n_embd,
            )
            .expect("combine token");
        }
        report("combine attn", &residual_b, &residual_s);

        // Mix antes da FFN.
        let res_t = matrix(&residual_b, n, hc_dim);
        let mut mixed_b = Tensor::zeros_f32(Shape::new(vec![n, n_embd])).expect("mixed");
        let mut inject_b = Tensor::zeros_f32(Shape::new(vec![n, hc])).expect("inject");
        block
            .ffn_mix
            .mix_batch(
                &backend,
                &res_t,
                &mut mixed_b,
                Some(&mut inject_b),
                &mut hc_b,
            )
            .expect("mix lote");
        let mut mixed_s = vec![0.0f32; n * n_embd];
        let mut inject_s = vec![0.0f32; n * hc];
        for t in 0..n {
            block
                .ffn_mix
                .mix(
                    &backend,
                    &residual_s[t * hc_dim..(t + 1) * hc_dim],
                    &mut mixed_s[t * n_embd..(t + 1) * n_embd],
                    Some(&mut inject_s[t * hc..(t + 1) * hc]),
                    &mut hc_s,
                )
                .expect("mix token");
        }
        let mixed_b_data = mixed_b.as_f32().expect("F32").to_vec();
        report("ffn mix", &mixed_b_data, &mixed_s);
        report("ffn inject", inject_b.as_f32().expect("F32"), &inject_s);

        // MoE.
        let input_t = matrix(&mixed_b_data, n, n_embd);
        let mut out_b = Tensor::zeros_f32(Shape::new(vec![n, n_embd])).expect("moe out");
        let mut scratch_b = MoeBatchScratch::new(&block.ffn, n).expect("moe lote scratch");
        block
            .ffn
            .forward_batch(&backend, &input_t, &mut out_b, &mut scratch_b)
            .expect("moe lote");
        let mut out_s = vec![0.0f32; n * n_embd];
        let mut scratch_s = MoeScratch::new(&block.ffn).expect("moe token scratch");
        for t in 0..n {
            block
                .ffn
                .forward(
                    &backend,
                    &mixed_s[t * n_embd..(t + 1) * n_embd],
                    &mut out_s[t * n_embd..(t + 1) * n_embd],
                    &mut scratch_s,
                )
                .expect("moe token");
        }
        let out_b_data = out_b.as_f32().expect("F32").to_vec();
        report("moe", &out_b_data, &out_s);

        // Combine da FFN.
        let block_b = matrix(&out_b_data, n, n_embd);
        let mut res_t = matrix(&residual_b, n, hc_dim);
        hc::combine_batch(&mut res_t, &block_b, &inject_b, n_embd).expect("combine lote");
        residual_b = res_t.as_f32().expect("F32").to_vec();
        for t in 0..n {
            hc::combine(
                &mut residual_s[t * hc_dim..(t + 1) * hc_dim],
                &out_s[t * n_embd..(t + 1) * n_embd],
                &inject_s[t * hc..(t + 1) * hc],
                n_embd,
            )
            .expect("combine token");
        }
        let diff = check(&format!("L{li} combine ffn"), &residual_b, &residual_s);
        if diff > 1e-3 {
            println!("divergência grande a partir da camada {li}; interrompendo");
            break;
        }
    }

    // Cabeça final.
    let res_t = matrix(&residual_b, n, hc_dim);
    let mut hidden_b = Tensor::zeros_f32(Shape::new(vec![n, n_embd])).expect("hidden");
    model
        .weights
        .head
        .mix_batch(&backend, &res_t, &mut hidden_b, None, &mut hc_b)
        .expect("head lote");
    let mut hidden_s = vec![0.0f32; n * n_embd];
    for t in 0..n {
        model
            .weights
            .head
            .mix(
                &backend,
                &residual_s[t * hc_dim..(t + 1) * hc_dim],
                &mut hidden_s[t * n_embd..(t + 1) * n_embd],
                None,
                &mut hc_s,
            )
            .expect("head token");
    }
    check("head", hidden_b.as_f32().expect("F32"), &hidden_s);
}
