//! GGUF sintético mínimo para os testes do runtime.

#![allow(dead_code)]

use std::io::Write;

use tempfile::NamedTempFile;

/// Dimensões do modelo de teste.
pub const N_VOCAB: usize = 4;
pub const N_EMBD: usize = 4;
pub const N_LAYERS: usize = 1;
pub const N_HEADS: usize = 2;
pub const N_KV_HEADS: usize = 1;
pub const HEAD_DIM: usize = 2;
pub const N_FFN: usize = 4;

fn push_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn align_up(value: usize, alignment: usize) -> usize {
    let remainder = value % alignment;
    if remainder == 0 {
        value
    } else {
        value + (alignment - remainder)
    }
}

/// Construtor GGUF v3 simplificado.
pub struct Builder {
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<u8>,
    n_tensors: u64,
    data: Vec<u8>,
}

impl Builder {
    pub fn new() -> Self {
        Self {
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
            n_tensors: 0,
            data: Vec::new(),
        }
    }

    pub fn meta_u32(mut self, key: &str, value: u32) -> Self {
        push_string(&mut self.kv, key);
        push_u32(&mut self.kv, 4);
        push_u32(&mut self.kv, value);
        self.n_kv += 1;
        self
    }

    pub fn meta_f32(mut self, key: &str, value: f32) -> Self {
        push_string(&mut self.kv, key);
        push_u32(&mut self.kv, 6);
        self.kv.extend_from_slice(&value.to_le_bytes());
        self.n_kv += 1;
        self
    }

    pub fn meta_str(mut self, key: &str, value: &str) -> Self {
        push_string(&mut self.kv, key);
        push_u32(&mut self.kv, 8);
        push_string(&mut self.kv, value);
        self.n_kv += 1;
        self
    }

    /// Adiciona array GGUF de booleanos.
    pub fn meta_bools(mut self, key: &str, values: &[bool]) -> Self {
        push_string(&mut self.kv, key);
        push_u32(&mut self.kv, 9);
        push_u32(&mut self.kv, 7);
        self.kv
            .extend_from_slice(&(values.len() as u64).to_le_bytes());
        self.kv.extend(values.iter().map(|value| u8::from(*value)));
        self.n_kv += 1;
        self
    }

    /// Adiciona tensor F32; `dims` em ordem GGUF (`ne[0]` primeiro).
    pub fn tensor_f32(mut self, name: &str, dims: &[u64], values: &[f32]) -> Self {
        let padded = align_up(self.data.len(), 32);
        self.data.resize(padded, 0);
        let offset = self.data.len() as u64;
        for value in values {
            self.data.extend_from_slice(&value.to_le_bytes());
        }
        push_string(&mut self.tensors, name);
        push_u32(&mut self.tensors, dims.len() as u32);
        for &dim in dims {
            self.tensors.extend_from_slice(&dim.to_le_bytes());
        }
        self.tensors.extend_from_slice(&0i32.to_le_bytes());
        self.tensors.extend_from_slice(&offset.to_le_bytes());
        self.n_tensors += 1;
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        push_u32(&mut out, 3);
        out.extend_from_slice(&self.n_tensors.to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kv);
        out.extend_from_slice(&self.tensors);
        if self.n_tensors > 0 {
            let padded = align_up(out.len(), 32);
            out.resize(padded, 0);
        }
        out.extend_from_slice(&self.data);
        out
    }
}

/// Metadados de configuração do modelo de teste.
pub fn llama_meta(builder: Builder) -> Builder {
    builder
        .meta_str("general.architecture", "llama")
        .meta_u32("llama.embedding_length", N_EMBD as u32)
        .meta_u32("llama.block_count", N_LAYERS as u32)
        .meta_u32("llama.attention.head_count", N_HEADS as u32)
        .meta_u32("llama.attention.head_count_kv", N_KV_HEADS as u32)
        .meta_u32("llama.feed_forward_length", N_FFN as u32)
        .meta_u32("llama.context_length", 8)
        .meta_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
        .meta_f32("llama.rope.freq_base", 10_000.0)
}

/// Valores determinísticos para preencher tensores.
fn values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Monta um GGUF Llama F32 mínimo e válido.
pub fn tiny_gguf() -> Vec<u8> {
    let mut builder = llama_meta(Builder::new());
    let q_dim = N_HEADS * HEAD_DIM;
    let kv_dim = N_KV_HEADS * HEAD_DIM;
    builder = builder.tensor_f32(
        "token_embd.weight",
        &[N_EMBD as u64, N_VOCAB as u64],
        &values(1, N_VOCAB * N_EMBD, 0.4),
    );
    builder = builder.tensor_f32("output_norm.weight", &[N_EMBD as u64], &[1.0f32; N_EMBD]);
    builder = builder.tensor_f32(
        "blk.0.attn_norm.weight",
        &[N_EMBD as u64],
        &[1.0f32; N_EMBD],
    );
    builder = builder.tensor_f32(
        "blk.0.attn_q.weight",
        &[N_EMBD as u64, q_dim as u64],
        &values(2, q_dim * N_EMBD, 0.3),
    );
    builder = builder.tensor_f32(
        "blk.0.attn_k.weight",
        &[N_EMBD as u64, kv_dim as u64],
        &values(3, kv_dim * N_EMBD, 0.3),
    );
    builder = builder.tensor_f32(
        "blk.0.attn_v.weight",
        &[N_EMBD as u64, kv_dim as u64],
        &values(4, kv_dim * N_EMBD, 0.3),
    );
    builder = builder.tensor_f32(
        "blk.0.attn_output.weight",
        &[q_dim as u64, N_EMBD as u64],
        &values(5, N_EMBD * q_dim, 0.3),
    );
    builder = builder.tensor_f32("blk.0.ffn_norm.weight", &[N_EMBD as u64], &[1.0f32; N_EMBD]);
    builder = builder.tensor_f32(
        "blk.0.ffn_gate.weight",
        &[N_EMBD as u64, N_FFN as u64],
        &values(6, N_FFN * N_EMBD, 0.3),
    );
    builder = builder.tensor_f32(
        "blk.0.ffn_up.weight",
        &[N_EMBD as u64, N_FFN as u64],
        &values(7, N_FFN * N_EMBD, 0.3),
    );
    builder = builder.tensor_f32(
        "blk.0.ffn_down.weight",
        &[N_FFN as u64, N_EMBD as u64],
        &values(8, N_EMBD * N_FFN, 0.3),
    );
    builder.build()
}

/// Grava bytes em arquivo temporário.
pub fn write_temp(bytes: &[u8]) -> NamedTempFile {
    let mut file = NamedTempFile::new().expect("criar arquivo temporário");
    file.write_all(bytes).expect("escrever fixture");
    file.flush().expect("flush da fixture");
    file
}
