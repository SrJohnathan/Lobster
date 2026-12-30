//! Diagnóstico opt-in do caminho híbrido (Vulkan) contra o CPU no Qwen4 real.
//!
//! Replica o passo de decode camada a camada com o mesmo estado inicial nos
//! dois caminhos e aponta a primeira camada delta net cuja saída diverge,
//! comparando também o produto `qkv`/`z` da GPU contra o CPU no mesmo vetor
//! de entrada. Serve para investigar paridade; o critério de aceite fica no
//! teste opt-in `tests/qwen4_hybrid_real.rs`.
//!
//! Requer `LOBSTER_QWEN4_SHARD1`; execute com
//! `LOBSTER_QWEN4_SHARD1=<shard1> cargo test -p lobster-llm-models --release --lib hibrido_real -- --ignored --nocapture`.

use std::path::PathBuf;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufSet;

use super::super::blocks::AttentionWeights;
use super::super::delta_net::QkvzWeights;
use super::super::hc;
use super::super::{Qwen4Cache, Qwen4Model};

fn shard1_path() -> PathBuf {
    std::env::var_os("LOBSTER_QWEN4_SHARD1")
        .map(PathBuf::from)
        .expect("defina LOBSTER_QWEN4_SHARD1 com o primeiro shard")
}

// Maior diferença absoluta entre dois vetores de mesmo tamanho.
fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "tamanho divergente");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// Índice do maior logit (menor índice em empate).
fn argmax(values: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (index, &value) in values.iter().enumerate() {
        if value > best.1 {
            best = (index, value);
        }
    }
    best.0 as u32
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn diagnostica_hibrido_por_camada() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let cpu = CpuBackend::with_threads(4).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("preload híbrido");

    let prompt: Vec<u32> = (0..16)
        .map(|i| ((i * 7 + 1) % config.n_vocab) as u32)
        .collect();
    let mut cache_hib = Qwen4Cache::new(&config, 128).expect("cache híbrido");
    let mut cache_cpu = Qwen4Cache::new(&config, 128).expect("cache cpu");
    let out_h = model
        .forward_tokens_hybrid(&cpu, &gpu, &prompt, &mut cache_hib)
        .expect("prefill híbrido");
    let out_c = model
        .forward_tokens(&cpu, &prompt, &mut cache_cpu)
        .expect("prefill cpu");
    println!("prefill dif {:.3e}", max_abs(&out_h, &out_c));
    let last = &out_c[out_c.len() - n_embd..];
    let mut token = argmax(&model.logits(&cpu, last).expect("logits"));

    for passo in 0..6 {
        let mut ws = model.workspace().expect("workspace");
        cpu.embedding(&model.weights.token_embd, token as usize, &mut ws.embedding)
            .expect("embedding");
        let emb = ws.embedding.as_f32().expect("embedding F32").to_vec();
        ws.residual.clear();
        for _ in 0..hc_count {
            ws.residual.extend_from_slice(&emb);
        }
        let mut delta_divergente: Option<usize> = None;
        for (li, block) in model.weights.blocks.iter().enumerate() {
            if let Some(ple) = &model.weights.ple {
                if ple.layer() == li {
                    ws.residual = ple
                        .forward_token(&cpu, &ws.residual, token, &mut cache_cpu)
                        .expect("ple");
                }
            }
            block
                .attn_mix
                .mix(
                    &cpu,
                    &ws.residual,
                    &mut ws.mixed,
                    Some(&mut ws.inject),
                    &mut ws.hc,
                )
                .expect("attn mix");
            ws.block = match &block.attn {
                AttentionWeights::Qsa(layer) => layer
                    .forward_token(&cpu, &ws.mixed, &mut cache_cpu)
                    .expect("qsa"),
                AttentionWeights::Delta(layer) => {
                    let out_c = layer
                        .forward_token(&cpu, &ws.mixed, &mut cache_cpu)
                        .expect("delta cpu");
                    let out_g = layer
                        .forward_token_with_gpu(&cpu, Some(&gpu), &ws.mixed, &mut cache_hib)
                        .expect("delta híbrido");
                    let dif = max_abs(&out_g, &out_c);
                    if dif > 0.0 {
                        if delta_divergente.is_none() {
                            delta_divergente = Some(li);
                        }
                        println!(
                            "passo {passo} camada {li}: delta dif {dif:.3e} (max |saída| {:.3})",
                            out_c.iter().map(|v| v.abs()).fold(0.0f32, f32::max)
                        );
                        let entrada = Tensor::from_f32(Shape::new(vec![n_embd]), ws.mixed.clone())
                            .expect("entrada");
                        let pesos: Vec<(&str, &Tensor, usize)> = match &layer.qkvz {
                            QkvzWeights::Merged(w) => {
                                vec![("qkvz", w, layer.channels + layer.value_dim)]
                            }
                            QkvzWeights::Separate { qkv, gate } => {
                                vec![
                                    ("qkv", qkv, layer.channels),
                                    ("gate", gate, layer.value_dim),
                                ]
                            }
                        };
                        for (nome, peso, rows) in pesos {
                            let mut og = Tensor::zeros_f32(Shape::new(vec![rows])).expect("gpu");
                            let mut oc = Tensor::zeros_f32(Shape::new(vec![rows])).expect("cpu");
                            gpu.mat_vec(peso, &entrada, &mut og).expect("mat_vec gpu");
                            cpu.mat_vec(peso, &entrada, &mut oc).expect("mat_vec cpu");
                            let d = max_abs(og.as_f32().unwrap(), oc.as_f32().unwrap());
                            let maior = oc
                                .as_f32()
                                .unwrap()
                                .iter()
                                .map(|v| v.abs())
                                .fold(0.0f32, f32::max);
                            println!("  {nome}: dif {d:.3e} (max |y| {maior:.3e})");
                            if d > 0.0 {
                                // Procura blocos de ativação em empate (ou perto)
                                // no arredondamento da escala F16 e dos quants.
                                for (blk, chunk) in ws.mixed.chunks_exact(32).enumerate() {
                                    let amax = chunk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                                    let escala = amax / 127.0;
                                    let mant = escala.to_bits() & 0x7f_ffff;
                                    let tie_f16 = (mant & 0x1fff) == 0x1000;
                                    let inverse = 1.0f32 / escala;
                                    let mut perto = 0usize;
                                    for &v in chunk {
                                        let s = v * inverse;
                                        let dist = ((s - s.trunc()).abs() - 0.5).abs();
                                        if dist < 1e-5 {
                                            perto += 1;
                                            let sinal = if v >= 0.0 { 0.5 } else { -0.5 };
                                            let fundido = if v >= 0.0 {
                                                v.mul_add(inverse, sinal).floor()
                                            } else {
                                                v.mul_add(inverse, sinal).ceil()
                                            };
                                            let exato = f64::from(v) / f64::from(escala);
                                            println!(
                                                "      v {v:.9e} inv {inverse:.9e} s {s:.9e} round {} fundido {fundido} exato {exato:.12}",
                                                s.round()
                                            );
                                        }
                                    }
                                    if tie_f16 || perto > 0 {
                                        println!(
                                            "    bloco {blk}: amax {amax:.6e} escala {escala:.9e} tie_f16 {tie_f16} perto_meio {perto}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    out_c
                }
            };
            hc::combine(&mut ws.residual, &ws.block, &ws.inject, n_embd).expect("combine");
            block
                .ffn_mix
                .mix(
                    &cpu,
                    &ws.residual,
                    &mut ws.mixed,
                    Some(&mut ws.inject),
                    &mut ws.hc,
                )
                .expect("ffn mix");
            block
                .ffn
                .forward(&cpu, &ws.mixed, &mut ws.block, &mut ws.moe[li])
                .expect("moe");
            hc::combine(&mut ws.residual, &ws.block, &ws.inject, n_embd).expect("combine");
        }
        model
            .weights
            .head
            .mix(&cpu, &ws.residual, &mut ws.hidden, None, &mut ws.hc)
            .expect("head");
        let logits = model.logits(&cpu, &ws.hidden).expect("logits");
        println!(
            "passo {passo}: token {token} | delta divergente {delta_divergente:?} | top1 {}",
            argmax(&logits)
        );
        token = argmax(&logits);
        cache_cpu.advance().expect("avançar cpu");
        cache_hib.advance().expect("avançar híbrido");
    }
}
