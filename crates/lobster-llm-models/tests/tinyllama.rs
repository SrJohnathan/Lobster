//! Teste opt-in de carregamento do TinyLlama real (Q4_K_M).
//!
//! Requer `vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`; execute com
//! `cargo test -p lobster-llm-models --test tinyllama -- --ignored`.

use std::path::PathBuf;

use lobster_core_quant::{q4_k, q6_k};
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::LlamaModel;

/// Caminho do TinyLlama versionado localmente em `vendor/`.
fn tinyllama_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
}

/// Hash FNV-1a dos bits `f32` little-endian de um bloco decodificado.
fn fnv(values: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Copia `N` bytes a partir de `offset` para um bloco de tamanho fixo.
fn block_bytes<const N: usize>(data: &[u8], offset: usize) -> [u8; N] {
    let mut block = [0u8; N];
    block.copy_from_slice(&data[offset..offset + N]);
    block
}

#[test]
#[ignore = "requer vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"]
fn carrega_tinyllama_quantizado() {
    let path = tinyllama_path();
    let gguf = GgufFile::open(&path).expect("abrir TinyLlama");
    let model = LlamaModel::from_gguf(&gguf).expect("carregar pesos quantizados do TinyLlama");
    let config = model.config();
    assert_eq!(config.n_vocab, 32000);
    assert_eq!(config.n_embd, 2048);
    assert_eq!(config.n_layers, 22);
    assert_eq!(config.n_heads, 32);
    assert_eq!(config.n_kv_heads, 4);
    assert_eq!(config.n_ffn, 5632);
    assert_eq!(config.head_dim, 64);
    assert_eq!(config.rope_dim, 64);
    assert!(model.new_cache(8).is_ok());
}

#[test]
#[ignore = "requer vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"]
fn dequantizacao_de_blocos_do_tinyllama_bate_com_referencia() {
    let gguf = GgufFile::open(tinyllama_path()).expect("abrir TinyLlama");

    // Hashes dos bits f32 dos dois primeiros blocos de cada tensor, gerados por
    // uma implementação independente em Python do layout de ggml-quants.c
    // (llama.cpp, MIT) diretamente sobre os bytes deste arquivo.
    let q4_cases = [
        (
            "blk.0.attn_q.weight",
            0x4762_b936_b70b_bdf2u64,
            0x1a7a_2ed4_4136_7e86u64,
        ),
        (
            "blk.0.attn_k.weight",
            0x252f_1fa9_cf62_1896u64,
            0xd0f1_6d7a_8638_9f5du64,
        ),
        (
            "token_embd.weight",
            0xe81d_61e7_8e85_e5ecu64,
            0x27a8_44d1_6043_0341u64,
        ),
    ];
    for (name, first, second) in q4_cases {
        let info = gguf.tensor(name).expect("tensor Q4_K");
        let bytes = gguf.tensor_data(info).expect("dados do tensor");
        let mut output = [0.0f32; q4_k::BLOCK_VALUES];
        q4_k::dequantize_block(&block_bytes::<{ q4_k::BLOCK_BYTES }>(bytes, 0), &mut output);
        assert_eq!(fnv(&output), first, "{name}: bloco 0");
        q4_k::dequantize_block(
            &block_bytes::<{ q4_k::BLOCK_BYTES }>(bytes, q4_k::BLOCK_BYTES),
            &mut output,
        );
        assert_eq!(fnv(&output), second, "{name}: bloco 1");
    }

    let q6_cases = [
        (
            "blk.0.ffn_down.weight",
            0x8446_838a_5209_d6e5u64,
            0xdaf8_b9bb_7ad6_0d05u64,
        ),
        (
            "output.weight",
            0xb831_cc24_a731_bdaau64,
            0x96b6_6a2f_b21c_c63cu64,
        ),
    ];
    for (name, first, second) in q6_cases {
        let info = gguf.tensor(name).expect("tensor Q6_K");
        let bytes = gguf.tensor_data(info).expect("dados do tensor");
        let mut output = [0.0f32; q6_k::BLOCK_VALUES];
        q6_k::dequantize_block(&block_bytes::<{ q6_k::BLOCK_BYTES }>(bytes, 0), &mut output);
        assert_eq!(fnv(&output), first, "{name}: bloco 0");
        q6_k::dequantize_block(
            &block_bytes::<{ q6_k::BLOCK_BYTES }>(bytes, q6_k::BLOCK_BYTES),
            &mut output,
        );
        assert_eq!(fnv(&output), second, "{name}: bloco 1");
    }
}
