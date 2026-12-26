//! Modelo Llama sintético com pesos quantizados para testes de ponta a ponta.

use std::collections::BTreeMap;

use lobster_core_quant::{q4_0, q4_k, q5_k, q6_k, q8_0};
use lobster_core_tensor::DType;

use super::builder::ModelBuilder;

/// Tamanho do vocabulário do modelo quantizado de teste.
pub const N_VOCAB: usize = 4;
/// Dimensão do embedding (múltipla de 256 para Q4_K/Q6_K).
pub const N_EMBD: usize = 256;
/// Quantidade de blocos transformer.
pub const N_LAYERS: usize = 1;
/// Cabeças de query.
pub const N_HEADS: usize = 4;
/// Cabeças de chave/valor (GQA com grupo 2).
pub const N_KV_HEADS: usize = 2;
/// Dimensão de cada cabeça.
pub const HEAD_DIM: usize = 64;
/// Dimensão da camada feed-forward.
pub const N_FFN: usize = 256;
/// Dimensões rotacionadas pelo RoPE.
pub const ROPE_DIM: usize = 64;
/// Tamanho de contexto declarado.
pub const CONTEXT_LENGTH: usize = 16;
/// Epsilon do RMSNorm.
pub const RMS_EPSILON: f32 = 1e-5;
/// Base de frequência do RoPE.
pub const ROPE_THETA: f32 = 10_000.0;

/// Matriz quantizada: tipo, bytes dos blocos e valores decodificados.
struct Matrix {
    dtype: DType,
    bytes: Vec<u8>,
    dequantized: Vec<f32>,
}

/// Pesos do modelo: matrizes quantizadas e normas em F32.
pub struct QuantModel {
    matrices: BTreeMap<String, Matrix>,
    norms: BTreeMap<String, Vec<f32>>,
}

impl QuantModel {
    /// Gera o modelo com todas as matrizes no formato quantizado informado.
    pub fn new(matrix_dtype: DType) -> Self {
        Self::build(&|_| matrix_dtype)
    }

    /// Gera o modelo com formatos mistos (Q4_K com algumas matrizes em Q6_K).
    pub fn mixed() -> Self {
        Self::build(&|name| match name {
            "output.weight" | "blk.0.attn_v.weight" | "blk.0.ffn_down.weight" => DType::Q6_K,
            _ => DType::Q4_K,
        })
    }

    /// Monta matrizes e normas determinísticas segundo o formato pedido.
    fn build(format: &dyn Fn(&str) -> DType) -> Self {
        let mut matrices = BTreeMap::new();
        for (name, rows, cols) in matrix_specs() {
            let dtype = format(name);
            let scale = if name == "token_embd.weight" {
                0.2
            } else {
                0.08
            };
            let values = random_values(name, rows * cols, scale);
            let mut bytes = vec![0u8; rows * cols / dtype.block_values() * dtype.block_bytes()];
            quantize_row(dtype, &values, &mut bytes).expect("quantizar matriz");
            let mut dequantized = vec![0.0f32; rows * cols];
            dequantize_row(dtype, &bytes, &mut dequantized).expect("dequantizar matriz");
            matrices.insert(
                name.to_owned(),
                Matrix {
                    dtype,
                    bytes,
                    dequantized,
                },
            );
        }
        let mut norms = BTreeMap::new();
        for name in norm_names() {
            norms.insert(name.to_owned(), random_norm(name, N_EMBD));
        }
        Self { matrices, norms }
    }

    /// Valores decodificados de uma matriz ou valores de uma norma.
    pub fn weight(&self, name: &str) -> &[f32] {
        if let Some(matrix) = self.matrices.get(name) {
            &matrix.dequantized
        } else {
            &self.norms[name]
        }
    }

    /// Serializa o modelo como GGUF v3 com as matrizes nos formatos escolhidos.
    pub fn to_gguf(&self) -> Vec<u8> {
        let mut builder = metadata_builder();
        for (name, rows, cols) in matrix_specs() {
            let matrix = &self.matrices[name];
            builder = builder.tensor(
                name,
                &[cols as u64, rows as u64],
                ggml_type_id(matrix.dtype),
                &matrix.bytes,
            );
        }
        for name in norm_names() {
            let values = &self.norms[name];
            let mut payload = Vec::with_capacity(values.len() * 4);
            for value in values {
                payload.extend_from_slice(&value.to_le_bytes());
            }
            builder = builder.tensor(name, &[values.len() as u64], 0, &payload);
        }
        builder.build()
    }
}

/// Metadados de configuração do modelo quantizado de teste.
fn metadata_builder() -> ModelBuilder {
    ModelBuilder::new()
        .meta_str("general.architecture", "llama")
        .meta_u32("llama.embedding_length", N_EMBD as u32)
        .meta_u32("llama.block_count", N_LAYERS as u32)
        .meta_u32("llama.attention.head_count", N_HEADS as u32)
        .meta_u32("llama.attention.head_count_kv", N_KV_HEADS as u32)
        .meta_u32("llama.feed_forward_length", N_FFN as u32)
        .meta_u32("llama.context_length", CONTEXT_LENGTH as u32)
        .meta_f32("llama.attention.layer_norm_rms_epsilon", RMS_EPSILON)
        .meta_f32("llama.rope.freq_base", ROPE_THETA)
        .meta_u32("llama.rope.dimension_count", ROPE_DIM as u32)
}

/// Matrizes do modelo na ordem `(nome, linhas, colunas)` row-major.
fn matrix_specs() -> Vec<(&'static str, usize, usize)> {
    let q_dim = N_HEADS * HEAD_DIM;
    let kv_dim = N_KV_HEADS * HEAD_DIM;
    vec![
        ("token_embd.weight", N_VOCAB, N_EMBD),
        ("output.weight", N_VOCAB, N_EMBD),
        ("blk.0.attn_q.weight", q_dim, N_EMBD),
        ("blk.0.attn_k.weight", kv_dim, N_EMBD),
        ("blk.0.attn_v.weight", kv_dim, N_EMBD),
        ("blk.0.attn_output.weight", N_EMBD, q_dim),
        ("blk.0.ffn_gate.weight", N_FFN, N_EMBD),
        ("blk.0.ffn_up.weight", N_FFN, N_EMBD),
        ("blk.0.ffn_down.weight", N_EMBD, N_FFN),
    ]
}

/// Nomes das normas mantidas em F32.
fn norm_names() -> [&'static str; 3] {
    [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
    ]
}

/// Identificador GGML do tipo quantizado.
fn ggml_type_id(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::Q4_0 => 2,
        DType::Q8_0 => 8,
        DType::Q4_K => 12,
        DType::Q5_K => 13,
        DType::Q6_K => 14,
        // IQ4_NL (20) e IQ4_XS (23) não têm quantizador de referência aqui.
        DType::IQ4_NL => 20,
        DType::IQ4_XS => 23,
    }
}

/// Despacha a quantização de referência para o formato pedido.
fn quantize_row(dtype: DType, values: &[f32], output: &mut [u8]) -> Result<(), String> {
    let result = match dtype {
        DType::Q8_0 => q8_0::quantize_row(values, output),
        DType::Q4_0 => q4_0::quantize_row(values, output),
        DType::Q4_K => q4_k::quantize_row(values, output),
        DType::Q5_K => q5_k::quantize_row(values, output),
        DType::Q6_K => q6_k::quantize_row(values, output),
        other => return Err(format!("tipo não quantizado: {}", other.as_str())),
    };
    result.map_err(|err| err.to_string())
}

/// Despacha a dequantização de referência para o formato pedido.
fn dequantize_row(dtype: DType, data: &[u8], output: &mut [f32]) -> Result<(), String> {
    let result = match dtype {
        DType::Q8_0 => q8_0::dequantize_row(data, output),
        DType::Q4_0 => q4_0::dequantize_row(data, output),
        DType::Q4_K => q4_k::dequantize_row(data, output),
        DType::Q5_K => q5_k::dequantize_row(data, output),
        DType::Q6_K => q6_k::dequantize_row(data, output),
        other => return Err(format!("tipo não quantizado: {}", other.as_str())),
    };
    result.map_err(|err| err.to_string())
}

/// Hash FNV-1a para dar sementes distintas a tensores distintos.
fn seed_for(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Valores pseudoaleatórios determinísticos no intervalo `[-scale, scale]`.
fn random_values(name: &str, count: usize, scale: f32) -> Vec<f32> {
    let mut seed = seed_for(name);
    (0..count)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Normas próximas de 1.0 para estabilizar o forward.
fn random_norm(name: &str, count: usize) -> Vec<f32> {
    let mut seed = seed_for(name);
    (0..count)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
            0.9 + unit * 0.2
        })
        .collect()
}
