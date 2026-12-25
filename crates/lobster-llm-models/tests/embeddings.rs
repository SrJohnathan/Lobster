//! Paridade entre tokens e embeddings explícitos.

mod common;

use common::{
    builder::write_temp,
    tiny::{N_EMBD, N_VOCAB, TinyModel},
};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::LlamaModel;

#[test]
fn embeddings_antecipam_o_mesmo_kv_e_logits() {
    let tiny = TinyModel::new(DType::F32);
    let file = write_temp(&tiny.to_gguf(true));
    let gguf = GgufFile::open(file.path()).expect("GGUF");
    let model = LlamaModel::from_gguf(&gguf).expect("modelo");
    let backend = CpuBackend::default();
    let tokens = [1u32, 4, 2];
    let table = tiny.weight("token_embd.weight");
    let values = tokens
        .iter()
        .flat_map(|&t| {
            let start = t as usize * N_EMBD;
            table[start..start + N_EMBD].iter().copied()
        })
        .collect();
    let embeddings =
        Tensor::from_f32(Shape::new(vec![tokens.len(), N_EMBD]), values).expect("embeddings");
    let mut a = model.new_cache(8).expect("cache");
    let mut b = model.new_cache(8).expect("cache");
    let mut logits_a = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("logits");
    let mut logits_b = Tensor::zeros_f32(Shape::new(vec![N_VOCAB])).expect("logits");
    model
        .forward(&backend, &tokens, &mut a, &mut logits_a)
        .expect("tokens");
    model
        .forward_embeddings(&backend, &embeddings, &mut b, &mut logits_b)
        .expect("embeddings");
    assert_eq!(a.len(), b.len());
    for (&x, &y) in logits_a
        .as_f32()
        .expect("F32")
        .iter()
        .zip(logits_b.as_f32().expect("F32"))
    {
        assert!((x - y).abs() < 1e-4 * (1.0 + x.abs()));
    }
    model
        .forward(&backend, &[3], &mut a, &mut logits_a)
        .expect("continuação");
    model
        .forward(&backend, &[3], &mut b, &mut logits_b)
        .expect("continuação");
    for (&x, &y) in logits_a
        .as_f32()
        .expect("F32")
        .iter()
        .zip(logits_b.as_f32().expect("F32"))
    {
        assert!((x - y).abs() < 1e-4 * (1.0 + x.abs()));
    }
    let invalid = Tensor::zeros_f32(Shape::new(vec![1, N_EMBD + 1])).expect("tensor");
    assert!(
        model
            .forward_embeddings(&backend, &invalid, &mut b, &mut logits_b)
            .is_err()
    );
    assert_eq!(b.len(), 4);
}
