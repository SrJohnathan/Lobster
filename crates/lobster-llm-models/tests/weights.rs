//! Testes de carregamento e validação dos pesos Llama.

mod common;

use common::builder::{ModelBuilder, write_temp};
use common::tiny::{
    N_EMBD, N_FFN, N_HEADS, N_KV_HEADS, N_LAYERS, N_VOCAB, TinyModel, add_matrix, add_vector,
    llama_metadata,
};
use lobster_core_tensor::DType;
use lobster_llm_gguf::{GgmlType, GgufFile};
use lobster_llm_models::{LlamaModel, ModelError};
use tempfile::NamedTempFile;

/// Abre o GGUF montado mantendo o arquivo temporário vivo.
fn open(builder: ModelBuilder) -> (NamedTempFile, GgufFile) {
    let bytes = builder.build();
    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("abrir GGUF de teste");
    (file, gguf)
}

/// Builder com `token_embd`, `output_norm` e a norma do bloco 0 em F32.
fn partial_model() -> ModelBuilder {
    let embd = vec![0.0f32; N_EMBD];
    let builder = llama_metadata(ModelBuilder::new());
    let builder = add_matrix(
        builder,
        "token_embd.weight",
        N_VOCAB,
        N_EMBD,
        &vec![0.0f32; N_VOCAB * N_EMBD],
        DType::F32,
    );
    let builder = add_vector(builder, "output_norm.weight", &embd, DType::F32);
    add_vector(builder, "blk.0.attn_norm.weight", &embd, DType::F32)
}

#[test]
fn modelos_f32_e_f16_carregam() {
    for dtype in [DType::F32, DType::F16] {
        let tiny = TinyModel::new(dtype);
        let bytes = tiny.to_gguf(true);
        let file = write_temp(&bytes);
        let gguf = GgufFile::open(file.path()).expect("abrir GGUF");
        let model = LlamaModel::from_gguf(&gguf).expect("carregar modelo");
        let config = model.config();
        assert_eq!(config.n_vocab, N_VOCAB);
        assert_eq!(config.n_embd, N_EMBD);
        assert_eq!(config.n_layers, N_LAYERS);
        assert_eq!(config.n_heads, N_HEADS);
        assert_eq!(config.n_kv_heads, N_KV_HEADS);
        assert_eq!(config.n_ffn, N_FFN);
        assert!(model.new_cache(4).is_ok());
    }
}

#[test]
fn tensor_ausente() {
    let (_file, gguf) = open(partial_model());
    let err = LlamaModel::from_gguf(&gguf).expect_err("tensor ausente");
    assert!(matches!(
        err,
        ModelError::MissingTensor(name) if name == "blk.0.attn_q.weight"
    ));
}

#[test]
fn forma_incompativel() {
    let q_dim = N_HEADS * (N_EMBD / N_HEADS);
    let builder = partial_model();
    let builder = add_matrix(
        builder,
        "blk.0.attn_q.weight",
        q_dim - 1,
        N_EMBD,
        &vec![0.0f32; (q_dim - 1) * N_EMBD],
        DType::F32,
    );
    let (_file, gguf) = open(builder);
    let err = LlamaModel::from_gguf(&gguf).expect_err("forma errada");
    match err {
        ModelError::TensorShapeMismatch {
            name,
            expected,
            actual,
        } => {
            assert_eq!(name, "blk.0.attn_q.weight");
            assert_eq!(expected, vec![q_dim, N_EMBD]);
            assert_eq!(actual, vec![q_dim - 1, N_EMBD]);
        }
        other => panic!("erro inesperado: {other}"),
    }
}

#[test]
fn tipo_nao_suportado() {
    // Modelo com embedding 32 para que a dimensão ne[0] seja múltipla do bloco Q4_1.
    let embd = 32usize;
    let zeros = vec![0.0f32; embd];
    let builder = ModelBuilder::new()
        .meta_str("general.architecture", "llama")
        .meta_u32("llama.embedding_length", embd as u32)
        .meta_u32("llama.block_count", 1)
        .meta_u32("llama.attention.head_count", 2)
        .meta_u32("llama.attention.head_count_kv", 1)
        .meta_u32("llama.feed_forward_length", 8);
    let builder = add_matrix(
        builder,
        "token_embd.weight",
        8,
        embd,
        &vec![0.0f32; 8 * embd],
        DType::F32,
    );
    let builder = add_vector(builder, "output_norm.weight", &zeros, DType::F32);
    let builder = add_vector(builder, "blk.0.attn_norm.weight", &zeros, DType::F32);
    // attn_q esperada: [embd, embd] = 1024 elementos → 32 blocos Q4_1 (20 bytes) = 640 bytes.
    let q4_1_payload = vec![0u8; 32 * 20];
    let builder = builder.tensor(
        "blk.0.attn_q.weight",
        &[embd as u64, embd as u64],
        3,
        &q4_1_payload,
    );
    let (_file, gguf) = open(builder);
    let err = LlamaModel::from_gguf(&gguf).expect_err("Q4_1 não suportado");
    assert!(matches!(
        err,
        ModelError::UnsupportedTensorType {
            name,
            ggml_type: GgmlType::Q4_1
        } if name == "blk.0.attn_q.weight"
    ));
}

#[test]
fn tensor_ausente_no_output_weight_e_opcional() {
    // Sem output.weight o modelo carrega; com output.weight de forma errada falha.
    let tiny = TinyModel::new(DType::F32);
    let bytes = tiny.to_gguf(false);
    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("abrir GGUF");
    assert!(LlamaModel::from_gguf(&gguf).is_ok());

    let builder = partial_model();
    let builder = add_matrix(
        builder,
        "output.weight",
        3,
        N_EMBD,
        &[0.0f32; 3 * N_EMBD],
        DType::F32,
    );
    let (_file, gguf) = open(builder);
    let err = LlamaModel::from_gguf(&gguf).expect_err("output.weight errado");
    assert!(matches!(
        err,
        ModelError::TensorShapeMismatch { name, .. } if name == "output.weight"
    ));
}

#[test]
fn dimensoes_de_blocos_sao_validadas() {
    // attn_k com dimensão KV errada deve falhar antes de chegar à atenção.
    let kv_dim = N_KV_HEADS * (N_EMBD / N_HEADS);
    let builder = partial_model();
    let builder = add_matrix(
        builder,
        "blk.0.attn_q.weight",
        N_HEADS * (N_EMBD / N_HEADS),
        N_EMBD,
        &vec![0.0f32; N_EMBD * N_EMBD],
        DType::F32,
    );
    let builder = add_matrix(
        builder,
        "blk.0.attn_k.weight",
        kv_dim + 1,
        N_EMBD,
        &vec![0.0f32; (kv_dim + 1) * N_EMBD],
        DType::F32,
    );
    let (_file, gguf) = open(builder);
    let err = LlamaModel::from_gguf(&gguf).expect_err("attn_k inválido");
    assert!(matches!(
        err,
        ModelError::TensorShapeMismatch { name, .. } if name == "blk.0.attn_k.weight"
    ));
}

#[test]
fn norm_quantizada_e_rejeitada() {
    let embd = 32usize;
    let builder = ModelBuilder::new()
        .meta_str("general.architecture", "llama")
        .meta_u32("llama.embedding_length", embd as u32)
        .meta_u32("llama.block_count", 1)
        .meta_u32("llama.attention.head_count", 2)
        .meta_u32("llama.attention.head_count_kv", 1)
        .meta_u32("llama.feed_forward_length", 8);
    let builder = add_matrix(
        builder,
        "token_embd.weight",
        8,
        embd,
        &vec![0.0f32; 8 * embd],
        DType::F32,
    );
    // output_norm é vetor [32]; 32 elementos = 1 bloco Q8_0 (34 bytes).
    let builder = builder.tensor("output_norm.weight", &[embd as u64], 8, &[0u8; 34]);
    let (_file, gguf) = open(builder);
    let err = LlamaModel::from_gguf(&gguf).expect_err("norma quantizada");
    assert!(matches!(
        err,
        ModelError::QuantizedTensorLayout {
            name,
            dtype: DType::Q8_0
        } if name == "output_norm.weight"
    ));
}

#[test]
fn ffn_com_dimensao_errada() {
    let builder = partial_model();
    let builder = add_matrix(
        builder,
        "blk.0.attn_q.weight",
        N_EMBD,
        N_EMBD,
        &vec![0.0f32; N_EMBD * N_EMBD],
        DType::F32,
    );
    let builder = add_matrix(
        builder,
        "blk.0.attn_k.weight",
        N_KV_HEADS * (N_EMBD / N_HEADS),
        N_EMBD,
        &[0.0f32; N_KV_HEADS * (N_EMBD / N_HEADS) * N_EMBD],
        DType::F32,
    );
    let builder = add_matrix(
        builder,
        "blk.0.attn_v.weight",
        N_KV_HEADS * (N_EMBD / N_HEADS),
        N_EMBD,
        &[0.0f32; N_KV_HEADS * (N_EMBD / N_HEADS) * N_EMBD],
        DType::F32,
    );
    let builder = add_matrix(
        builder,
        "blk.0.attn_output.weight",
        N_EMBD,
        N_EMBD,
        &vec![0.0f32; N_EMBD * N_EMBD],
        DType::F32,
    );
    let embd = vec![0.0f32; N_EMBD];
    let builder = add_vector(builder, "blk.0.ffn_norm.weight", &embd, DType::F32);
    let builder = add_matrix(
        builder,
        "blk.0.ffn_gate.weight",
        N_FFN,
        N_EMBD,
        &vec![0.0f32; N_FFN * N_EMBD],
        DType::F32,
    );
    let builder = add_matrix(
        builder,
        "blk.0.ffn_up.weight",
        N_FFN,
        N_EMBD,
        &vec![0.0f32; N_FFN * N_EMBD],
        DType::F32,
    );
    let builder = add_matrix(
        builder,
        "blk.0.ffn_down.weight",
        N_EMBD,
        N_FFN + 1,
        &vec![0.0f32; N_EMBD * (N_FFN + 1)],
        DType::F32,
    );
    let (_file, gguf) = open(builder);
    let err = LlamaModel::from_gguf(&gguf).expect_err("ffn_down inválido");
    assert!(matches!(
        err,
        ModelError::TensorShapeMismatch { name, .. } if name == "blk.0.ffn_down.weight"
    ));
}
