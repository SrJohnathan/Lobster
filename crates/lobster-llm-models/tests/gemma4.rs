//! Modelo Gemma 4 sintético com atenção local, global e KV compartilhado.

mod common;

use common::builder::{ModelBuilder, write_temp};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::{Architecture, Gemma4Model, LlamaConfig};

fn tensor(builder: ModelBuilder, name: &str, dims: &[u64], norm: bool) -> ModelBuilder {
    let count = dims.iter().product::<u64>() as usize;
    let seed: usize = name.bytes().map(usize::from).sum();
    let bytes: Vec<u8> = (0..count)
        .flat_map(|i| {
            let value = if norm {
                1.0
            } else {
                ((i * 7 + seed) % 23) as f32 / 50.0 - 0.2
            };
            value.to_le_bytes()
        })
        .collect();
    builder.tensor(name, dims, 0, &bytes)
}

fn fixture() -> Vec<u8> {
    let mut b = ModelBuilder::new()
        .meta_str("general.architecture", "gemma4")
        .meta_u32("gemma4.embedding_length", 4)
        .meta_u32("gemma4.block_count", 4)
        .meta_u32("gemma4.attention.head_count", 2)
        .meta_u32("gemma4.attention.head_count_kv", 1)
        .meta_u32("gemma4.attention.key_length", 4)
        .meta_u32("gemma4.attention.key_length_swa", 2)
        .meta_u32("gemma4.attention.shared_kv_layers", 2)
        .meta_u32("gemma4.attention.sliding_window", 2)
        .meta_u32("gemma4.embedding_length_per_layer_input", 2)
        .meta_u32("gemma4.feed_forward_length", 6)
        .meta_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
        .meta_f32("gemma4.final_logit_softcapping", 3.0)
        .meta_bools(
            "gemma4.attention.sliding_window_pattern",
            &[true, false, true, false],
        );
    b = tensor(b, "token_embd.weight", &[4, 5], false);
    b = tensor(b, "output_norm.weight", &[4], true);
    b = tensor(b, "per_layer_token_embd.weight", &[8, 5], false);
    b = tensor(b, "per_layer_model_proj.weight", &[4, 8], false);
    b = tensor(b, "per_layer_proj_norm.weight", &[2], true);
    for i in 0..4 {
        let dim = if i % 2 == 0 { 2 } else { 4 };
        let name = |s: &str| format!("blk.{i}.{s}.weight");
        for (suffix, dims, norm) in [
            ("attn_norm", vec![4], true),
            ("attn_q", vec![4, 2 * dim], false),
            ("attn_q_norm", vec![dim], true),
            ("attn_output", vec![2 * dim, 4], false),
            ("post_attention_norm", vec![4], true),
            ("ffn_norm", vec![4], true),
            ("ffn_gate", vec![4, 6], false),
            ("ffn_up", vec![4, 6], false),
            ("ffn_down", vec![6, 4], false),
            ("post_ffw_norm", vec![4], true),
            ("inp_gate", vec![4, 2], false),
            ("proj", vec![2, 4], false),
            ("post_norm", vec![4], true),
        ] {
            b = tensor(b, &name(suffix), &dims, norm);
        }
        if i < 2 {
            b = tensor(b, &name("attn_k"), &[4, dim], false);
            b = tensor(b, &name("attn_v"), &[4, dim], false);
            b = tensor(b, &name("attn_k_norm"), &[dim], true);
        }
    }
    b.build()
}

#[test]
fn causal_batch_matches_incremental_and_validates_cache() {
    let file = write_temp(&fixture());
    let gguf = GgufFile::open(file.path()).unwrap();
    assert_eq!(
        LlamaConfig::from_gguf(&gguf).unwrap().architecture,
        Architecture::Gemma4
    );
    let model = Gemma4Model::from_gguf(&gguf).unwrap();
    let backend = CpuBackend::default();
    let mut a = model.new_cache(4).unwrap();
    let mut b = model.new_cache(4).unwrap();
    let mut la = Tensor::zeros_f32(Shape::new(vec![5])).unwrap();
    let mut lb = Tensor::zeros_f32(Shape::new(vec![5])).unwrap();
    model
        .forward(&backend, &[1, 2, 3], &mut a, &mut la)
        .unwrap();
    for token in [1, 2, 3] {
        model.forward(&backend, &[token], &mut b, &mut lb).unwrap();
    }
    assert_eq!(la.as_f32(), lb.as_f32());
    assert_eq!(a.len(), 3);
    assert!(la.as_f32().unwrap().iter().all(|v| v.abs() <= 3.0));
    assert!(model.forward(&backend, &[5], &mut a, &mut la).is_err());
    assert!(model.forward(&backend, &[1, 2], &mut a, &mut la).is_err());
    assert_eq!(a.len(), 3);
    a.reset();
    assert!(a.is_empty());
}

#[test]
fn chunked_prefill_prunes_shared_kv_layers_without_changing_logits() {
    let file = write_temp(&fixture());
    let model = Gemma4Model::from_gguf(&GgufFile::open(file.path()).unwrap()).unwrap();
    let backend = CpuBackend::default();
    // Acima de GEMMA4_PREFILL_CHUNK (128): o primeiro lote não tem logits e
    // deve pular as camadas de KV compartilhado; o segundo mantém tudo.
    let tokens: Vec<u32> = (0..130).map(|i| ((i * 3 + 1) % 5) as u32).collect();
    let mut a = model.new_cache(130).unwrap();
    let mut b = model.new_cache(130).unwrap();
    let mut la = Tensor::zeros_f32(Shape::new(vec![5])).unwrap();
    let mut lb = Tensor::zeros_f32(Shape::new(vec![5])).unwrap();
    model.forward(&backend, &tokens, &mut a, &mut la).unwrap();
    for &token in &tokens {
        model.forward(&backend, &[token], &mut b, &mut lb).unwrap();
    }
    assert_eq!(a.len(), tokens.len());
    assert_eq!(b.len(), tokens.len());
    let max_diff = la
        .as_f32()
        .unwrap()
        .iter()
        .zip(lb.as_f32().unwrap())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "diferença máxima {max_diff}");
}

#[test]
fn media_embeddings_advance_the_same_causal_cache() {
    let file = write_temp(&fixture());
    let model = Gemma4Model::from_gguf(&GgufFile::open(file.path()).unwrap()).unwrap();
    let backend = CpuBackend::default();
    let mut cache = model.new_cache(3).unwrap();
    let mut logits = Tensor::zeros_f32(Shape::new(vec![5])).unwrap();
    let media = Tensor::from_f32(Shape::new(vec![2, 4]), vec![0.2; 8]).unwrap();
    model
        .forward_embeddings(&backend, &media, &mut cache, &mut logits)
        .unwrap();
    model
        .forward(&backend, &[1], &mut cache, &mut logits)
        .unwrap();
    assert_eq!(cache.len(), 3);
    assert!(logits.as_f32().unwrap().iter().all(|v| v.is_finite()));
    assert!(
        model
            .forward_embeddings(&backend, &media, &mut cache, &mut logits)
            .is_err()
    );
}
