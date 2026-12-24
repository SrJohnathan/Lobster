//! Modelo Llama miniatura determinístico para testes de ponta a ponta.

use std::collections::BTreeMap;

use lobster_core_tensor::{DType, F16};

use super::builder::ModelBuilder;

/// Tamanho do vocabulário do modelo sintético.
pub const N_VOCAB: usize = 7;
/// Dimensão do embedding.
pub const N_EMBD: usize = 8;
/// Quantidade de blocos transformer.
pub const N_LAYERS: usize = 2;
/// Cabeças de query.
pub const N_HEADS: usize = 2;
/// Cabeças de chave/valor (GQA com grupo 2).
pub const N_KV_HEADS: usize = 1;
/// Dimensão de cada cabeça.
pub const HEAD_DIM: usize = 4;
/// Dimensão da camada feed-forward.
pub const N_FFN: usize = 12;
/// Dimensões rotacionadas pelo RoPE.
pub const ROPE_DIM: usize = 4;
/// Tamanho de contexto declarado.
pub const CONTEXT_LENGTH: usize = 16;
/// Epsilon do RMSNorm.
pub const RMS_EPSILON: f32 = 1e-5;
/// Base de frequência do RoPE.
pub const ROPE_THETA: f32 = 10_000.0;

/// Pesos em F32 (já arredondados para F16 quando `dtype == F16`) e tipo do GGUF.
pub struct TinyModel {
    pub dtype: DType,
    pub weights: BTreeMap<String, Vec<f32>>,
}

impl TinyModel {
    /// Gera todos os pesos de forma determinística para o tipo informado.
    pub fn new(dtype: DType) -> Self {
        let mut weights = BTreeMap::new();
        let mut add = |name: &str, count: usize, scale: f32, near_one: bool| {
            weights.insert(
                name.to_owned(),
                random_values(name, count, scale, dtype, near_one),
            );
        };

        add("token_embd.weight", N_VOCAB * N_EMBD, 0.4, false);
        add("output_norm.weight", N_EMBD, 0.0, true);
        add("output.weight", N_VOCAB * N_EMBD, 0.4, false);
        let q_dim = N_HEADS * HEAD_DIM;
        let kv_dim = N_KV_HEADS * HEAD_DIM;
        for layer in 0..N_LAYERS {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}");
            add(&name("attn_norm.weight"), N_EMBD, 0.0, true);
            add(&name("attn_q.weight"), q_dim * N_EMBD, 0.3, false);
            add(&name("attn_k.weight"), kv_dim * N_EMBD, 0.3, false);
            add(&name("attn_v.weight"), kv_dim * N_EMBD, 0.3, false);
            add(&name("attn_output.weight"), N_EMBD * q_dim, 0.3, false);
            add(&name("ffn_norm.weight"), N_EMBD, 0.0, true);
            add(&name("ffn_gate.weight"), N_FFN * N_EMBD, 0.3, false);
            add(&name("ffn_up.weight"), N_FFN * N_EMBD, 0.3, false);
            add(&name("ffn_down.weight"), N_EMBD * N_FFN, 0.3, false);
        }
        Self { dtype, weights }
    }

    /// Acesso aos pesos pelo nome do tensor GGUF.
    pub fn weight(&self, name: &str) -> &[f32] {
        &self.weights[name]
    }

    /// Serializa o modelo como GGUF v3, opcionalmente sem `output.weight`.
    pub fn to_gguf(&self, include_output: bool) -> Vec<u8> {
        let mut builder = llama_metadata(ModelBuilder::new());
        builder = add_matrix(
            builder,
            "token_embd.weight",
            N_VOCAB,
            N_EMBD,
            self.weight("token_embd.weight"),
            self.dtype,
        );
        builder = add_vector(
            builder,
            "output_norm.weight",
            self.weight("output_norm.weight"),
            self.dtype,
        );
        if include_output {
            builder = add_matrix(
                builder,
                "output.weight",
                N_VOCAB,
                N_EMBD,
                self.weight("output.weight"),
                self.dtype,
            );
        }
        let q_dim = N_HEADS * HEAD_DIM;
        let kv_dim = N_KV_HEADS * HEAD_DIM;
        for layer in 0..N_LAYERS {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}");
            builder = add_vector(
                builder,
                &name("attn_norm.weight"),
                self.weight(&name("attn_norm.weight")),
                self.dtype,
            );
            builder = add_matrix(
                builder,
                &name("attn_q.weight"),
                q_dim,
                N_EMBD,
                self.weight(&name("attn_q.weight")),
                self.dtype,
            );
            builder = add_matrix(
                builder,
                &name("attn_k.weight"),
                kv_dim,
                N_EMBD,
                self.weight(&name("attn_k.weight")),
                self.dtype,
            );
            builder = add_matrix(
                builder,
                &name("attn_v.weight"),
                kv_dim,
                N_EMBD,
                self.weight(&name("attn_v.weight")),
                self.dtype,
            );
            builder = add_matrix(
                builder,
                &name("attn_output.weight"),
                N_EMBD,
                q_dim,
                self.weight(&name("attn_output.weight")),
                self.dtype,
            );
            builder = add_vector(
                builder,
                &name("ffn_norm.weight"),
                self.weight(&name("ffn_norm.weight")),
                self.dtype,
            );
            builder = add_matrix(
                builder,
                &name("ffn_gate.weight"),
                N_FFN,
                N_EMBD,
                self.weight(&name("ffn_gate.weight")),
                self.dtype,
            );
            builder = add_matrix(
                builder,
                &name("ffn_up.weight"),
                N_FFN,
                N_EMBD,
                self.weight(&name("ffn_up.weight")),
                self.dtype,
            );
            builder = add_matrix(
                builder,
                &name("ffn_down.weight"),
                N_EMBD,
                N_FFN,
                self.weight(&name("ffn_down.weight")),
                self.dtype,
            );
        }
        builder.build()
    }
}

/// Adiciona os metadados de configuração de um Llama miniatura.
pub fn llama_metadata(builder: ModelBuilder) -> ModelBuilder {
    builder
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

/// Adiciona uma matriz `[linhas, colunas]` (row-major) em ordem GGUF `ne[0]` primeiro.
pub fn add_matrix(
    builder: ModelBuilder,
    name: &str,
    rows: usize,
    cols: usize,
    data: &[f32],
    dtype: DType,
) -> ModelBuilder {
    assert_eq!(data.len(), rows * cols, "matriz {name} com tamanho errado");
    let payload = encode(data, dtype);
    builder.tensor(
        name,
        &[cols as u64, rows as u64],
        ggml_type_id(dtype),
        &payload,
    )
}

/// Adiciona um vetor `[n]`.
pub fn add_vector(builder: ModelBuilder, name: &str, data: &[f32], dtype: DType) -> ModelBuilder {
    let payload = encode(data, dtype);
    builder.tensor(name, &[data.len() as u64], ggml_type_id(dtype), &payload)
}

/// Serializa valores em little-endian no tipo GGUF correspondente.
pub fn encode(data: &[f32], dtype: DType) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    match dtype {
        DType::F32 => {
            for value in data {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        DType::F16 => {
            for value in data {
                out.extend_from_slice(&F16::from_f32(*value).to_bits().to_le_bytes());
            }
        }
        other => panic!("tipo não suportado no TinyModel: {}", other.as_str()),
    }
    out
}

/// Identificador numérico do tipo GGML usado no payload.
fn ggml_type_id(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        other => panic!("tipo não suportado no TinyModel: {}", other.as_str()),
    }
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

/// Gera valores pseudoaleatórios determinísticos no intervalo pedido.
fn random_values(name: &str, count: usize, scale: f32, dtype: DType, near_one: bool) -> Vec<f32> {
    let mut seed = seed_for(name);
    (0..count)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
            let raw = if near_one {
                1.0 + (unit - 0.5) * 0.2
            } else {
                (unit * 2.0 - 1.0) * scale
            };
            match dtype {
                DType::F32 => raw,
                DType::F16 => F16::from_f32(raw).to_f32(),
                other => panic!("tipo não suportado no TinyModel: {}", other.as_str()),
            }
        })
        .collect()
}
