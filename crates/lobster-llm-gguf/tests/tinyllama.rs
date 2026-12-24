//! Teste opt-in com o modelo real TinyLlama em `vendor/`.
//!
//! Não faz parte da suíte padrão (`#[ignore]`): depende do arquivo GGUF grande,
//! que não é versionado. Execute com:
//! `cargo test -p lobster-llm-gguf --test tinyllama -- --ignored`.

use std::path::{Path, PathBuf};

use lobster_llm_gguf::{GgmlType, GgufFile, MetadataValue};

/// Caminho do modelo: `LOBSTER_TEST_GGUF` ou o TinyLlama em `vendor/`.
fn model_path() -> PathBuf {
    if let Some(path) = std::env::var_os("LOBSTER_TEST_GGUF") {
        return PathBuf::from(path);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
}

#[test]
#[ignore = "requer o GGUF TinyLlama em vendor/ (não versionado)"]
fn tinyllama_q4_k_m_abre_e_valida_tensores() {
    let path = model_path();
    let gguf = GgufFile::open(&path).expect("abrir TinyLlama");

    assert_eq!(gguf.version(), 3);
    assert_eq!(gguf.alignment(), 32);
    assert_eq!(gguf.data_offset() % 32, 0);
    assert_eq!(gguf.metadata().len(), 23);
    assert_eq!(gguf.tensors().len(), 201);

    let metadata = gguf.metadata();
    assert_eq!(metadata.get_str("general.architecture"), Some("llama"));
    assert_eq!(metadata.get_str("tokenizer.ggml.model"), Some("llama"));
    assert_eq!(metadata.get_u32("llama.embedding_length"), Some(2048));
    assert_eq!(metadata.get_u32("llama.block_count"), Some(22));
    assert_eq!(metadata.get_u32("llama.attention.head_count"), Some(32));
    assert_eq!(metadata.get_u32("llama.attention.head_count_kv"), Some(4));
    assert_eq!(metadata.get_u32("tokenizer.ggml.bos_token_id"), Some(1));
    assert_eq!(metadata.get_u32("tokenizer.ggml.eos_token_id"), Some(2));
    assert_eq!(metadata.get_u32("tokenizer.ggml.unknown_token_id"), Some(0));

    let tokens = metadata
        .get("tokenizer.ggml.tokens")
        .and_then(MetadataValue::as_array)
        .and_then(|array| array.as_strings())
        .expect("array de tokens");
    assert_eq!(tokens.len(), 32_000);
    let scores = metadata
        .get("tokenizer.ggml.scores")
        .and_then(MetadataValue::as_array)
        .and_then(|array| array.as_f32s())
        .expect("array de scores");
    assert_eq!(scores.len(), 32_000);
    let token_types = metadata
        .get("tokenizer.ggml.token_type")
        .and_then(MetadataValue::as_array)
        .and_then(|array| array.as_i32s())
        .expect("array de token_type");
    assert_eq!(token_types.len(), 32_000);

    let output = gguf.tensor("output.weight").expect("output.weight");
    assert_eq!(output.ggml_type(), GgmlType::Q6_K);
    assert_eq!(output.dims(), &[2048, 32000]);
    assert_eq!(output.byte_size(), 53_760_000);
    let embd = gguf.tensor("token_embd.weight").expect("token_embd.weight");
    assert_eq!(embd.ggml_type(), GgmlType::Q4_K);
    assert_eq!(embd.dims(), &[2048, 32000]);
    assert_eq!(embd.byte_size(), 36_864_000);

    // Todos os tensores devem estar alinhados e com a fatia de dados acessível.
    let mut total = 0u64;
    for tensor in gguf.tensors() {
        assert_eq!(tensor.offset() % gguf.alignment(), 0, "{}", tensor.name());
        let data = gguf.tensor_data(tensor).expect("dados do tensor");
        assert_eq!(data.len() as u64, tensor.byte_size(), "{}", tensor.name());
        total = total
            .checked_add(tensor.byte_size())
            .expect("soma dos tensores");
    }
    assert!(total <= gguf.data().len() as u64);
}
