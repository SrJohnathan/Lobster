//! Utilitários dos testes do Qwen4: metadados e pesos sintéticos em GGUF.

use super::builder::{ModelBuilder, write_temp};
use lobster_core_quant::q8_0;
use lobster_llm_gguf::GgufSet;

/// Dimensões pequenas do GGUF sintético usadas pelos testes Qwen4.
pub const N_EMBD: usize = 32;
pub const N_VOCAB: usize = 16;
pub const BLOCKS: usize = 5;
pub const N_LAYERS: usize = 4;
pub const HC: usize = 4;
pub const LOW_RANK: usize = 8;
pub const EPSILON: f32 = 1e-6;
pub const HC_DIM: usize = HC * N_EMBD;
/// Especialistas roteados por camada nos pesos sintéticos.
pub const N_EXPERT: usize = 4;
/// Especialistas usados por token nos metadados sintéticos.
pub const N_EXPERT_USED: usize = 2;
/// Largura FFN de cada especialista (múltipla do bloco Q8_0).
pub const EXPERT_FF: usize = 32;
/// Largura FFN do especialista compartilhado.
pub const SHARED_FF: usize = 32;
/// Tipo GGML do Q8_0 usado nas pilhas de especialistas.
const GGML_TYPE_Q8_0: i32 = 8;

/// Item de metadado serializável pelo construtor de GGUF dos testes.
#[derive(Clone)]
pub enum Meta {
    U32(&'static str, u32),
    F32(&'static str, f32),
    Str(&'static str, &'static str),
    BoolArray(&'static str, Vec<bool>),
    I32Array(&'static str, Vec<i32>),
    U64Array(&'static str, Vec<u64>),
}

/// Metadados válidos de um `qwen4exp` sintético (PLE na camada 0, QSA na 1 e MTP).
pub fn valid_meta() -> Vec<Meta> {
    vec![
        Meta::Str("general.architecture", "qwen4exp"),
        Meta::U32("qwen4exp.block_count", BLOCKS as u32),
        Meta::U32("qwen4exp.context_length", 128),
        Meta::U32("qwen4exp.embedding_length", N_EMBD as u32),
        Meta::U32("qwen4exp.attention.head_count", 4),
        Meta::U32("qwen4exp.attention.head_count_kv", 2),
        Meta::U32("qwen4exp.attention.key_length", 8),
        Meta::U32("qwen4exp.attention.value_length", 8),
        Meta::F32("qwen4exp.attention.layer_norm_rms_epsilon", EPSILON),
        Meta::F32("qwen4exp.rope.freq_base", 10_000.0),
        Meta::U32("qwen4exp.rope.dimension_count", 4),
        Meta::I32Array("qwen4exp.rope.dimension_sections", vec![1, 1, 0, 0]),
        Meta::U32("qwen4exp.nextn_predict_layers", 1),
        Meta::BoolArray(
            "qwen4exp.attention.recurrent_layers",
            vec![true, false, true, true, false],
        ),
        Meta::I32Array("qwen4exp.attention.compress_ratios", vec![0, 2, 0, 0, 2]),
        Meta::U32("qwen4exp.ssm.conv_kernel", 4),
        Meta::U32("qwen4exp.ssm.state_size", 4),
        Meta::U32("qwen4exp.ssm.group_count", 1),
        Meta::U32("qwen4exp.ssm.time_step_rank", 2),
        Meta::U32("qwen4exp.ssm.inner_size", 8),
        Meta::U32("qwen4exp.expert_count", N_EXPERT as u32),
        Meta::U32("qwen4exp.expert_used_count", N_EXPERT_USED as u32),
        Meta::U32("qwen4exp.expert_feed_forward_length", EXPERT_FF as u32),
        Meta::U32(
            "qwen4exp.expert_shared_feed_forward_length",
            SHARED_FF as u32,
        ),
        Meta::U32("qwen4exp.hyper_connection.count", HC as u32),
        Meta::U32("qwen4exp.hyper_connection.low_rank", LOW_RANK as u32),
        Meta::U32("qwen4exp.attention.indexer.head_count", 1),
        Meta::U32("qwen4exp.attention.indexer.key_length", 4),
        Meta::U32("qwen4exp.attention.indexer.top_k", 4),
        Meta::I32Array("qwen4exp.ple.layers", vec![0]),
        Meta::U32("qwen4exp.ple.ngram_size", 2),
        Meta::U32("qwen4exp.ple.heads_per_ngram", 1),
        Meta::U32("qwen4exp.ple.conv_kernel", 2),
        Meta::U32("qwen4exp.ple.eos_token_id", 1),
        Meta::U32("qwen4exp.ple.image_token_id", 2),
        Meta::U32("qwen4exp.embedding_length_per_layer_input", N_EMBD as u32),
        Meta::U64Array("qwen4exp.ple.layer_multipliers", vec![3, 5]),
        Meta::U64Array("qwen4exp.ple.head_offsets", vec![0]),
        Meta::U64Array("qwen4exp.ple.head_vocab_sizes", vec![10]),
    ]
}

/// Substitui um metadado `uint32` existente pelo valor informado.
pub fn set_u32(meta: &mut [Meta], key: &str, value: u32) {
    for item in meta {
        match item {
            Meta::U32(k, v) if *k == key => *v = value,
            _ => {}
        }
    }
}

/// Substitui um metadado `string` existente.
pub fn set_str(meta: &mut [Meta], key: &str, value: &'static str) {
    for item in meta {
        match item {
            Meta::Str(k, v) if *k == key => *v = value,
            _ => {}
        }
    }
}

/// Substitui um array `int32` existente.
pub fn set_i32_array(meta: &mut [Meta], key: &str, values: &[i32]) {
    for item in meta {
        match item {
            Meta::I32Array(k, v) if *k == key => *v = values.to_vec(),
            _ => {}
        }
    }
}

/// Substitui um array `bool` existente.
pub fn set_bool_array(meta: &mut [Meta], key: &str, values: &[bool]) {
    for item in meta {
        match item {
            Meta::BoolArray(k, v) if *k == key => *v = values.to_vec(),
            _ => {}
        }
    }
}

/// Substitui um array `uint64` existente.
pub fn set_u64_array(meta: &mut [Meta], key: &str, values: &[u64]) {
    for item in meta {
        match item {
            Meta::U64Array(k, v) if *k == key => *v = values.to_vec(),
            _ => {}
        }
    }
}

/// Remove um metadado existente.
pub fn remove_meta(meta: &mut Vec<Meta>, key: &str) {
    meta.retain(|item| match item {
        Meta::U32(k, _)
        | Meta::F32(k, _)
        | Meta::Str(k, _)
        | Meta::BoolArray(k, _)
        | Meta::I32Array(k, _)
        | Meta::U64Array(k, _) => *k != key,
    });
}

/// Valores pseudoaleatórios determinísticos no intervalo `[-scale, scale]`.
pub fn pseudo_values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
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

/// Codifica valores F32 little-endian para o payload GGUF.
pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Produto matriz-vetor escalar com matriz row-major `[rows, cols]`.
pub fn matvec(weight: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|row| (0..cols).map(|col| weight[row * cols + col] * x[col]).sum())
        .collect()
}

/// Pesos de um mixer HC: gama, matriz de baixo posto e projeção up.
pub struct MixData {
    pub norm: Vec<f32>,
    pub down: Vec<f32>,
    pub up: Vec<f32>,
}

/// Camada sintética com os dois mixers HC do tronco.
pub struct LayerData {
    pub attn: MixData,
    pub ffn: MixData,
}

/// Conjunto determinístico de pesos do esqueleto Qwen4 sintético.
pub struct Synthetic {
    pub embedding: Vec<f32>,
    pub output: Vec<f32>,
    pub head: MixData,
    pub layers: Vec<LayerData>,
    /// Cabeça HC própria do bloco MTP (`blk.N.nextn.hc_head`).
    pub mtp_head: MixData,
    /// Residual HC inicial usado no teste de paridade do MTP.
    pub mtp_h: Vec<f32>,
}

/// Gera os pesos sintéticos do esqueleto (mesmos valores para GGUF e referência).
pub fn synthetic() -> Synthetic {
    let mix = |seed: u64, down_rows: usize| MixData {
        norm: pseudo_values(seed, HC_DIM, 0.3)
            .into_iter()
            .map(|value| 1.0 + value)
            .collect(),
        down: pseudo_values(seed + 1, down_rows * HC_DIM, 0.2),
        up: pseudo_values(seed + 2, HC_DIM * LOW_RANK, 0.2),
    };
    let layers = (0..N_LAYERS)
        .map(|index| {
            let base = 1000 + index as u64 * 100;
            LayerData {
                attn: mix(base, LOW_RANK + HC),
                ffn: mix(base + 50, LOW_RANK + HC),
            }
        })
        .collect();
    Synthetic {
        embedding: pseudo_values(10, N_VOCAB * N_EMBD, 0.8),
        output: pseudo_values(11, N_VOCAB * N_EMBD, 0.3),
        head: mix(100, LOW_RANK),
        layers,
        mtp_head: mix(1400, LOW_RANK),
        mtp_h: pseudo_values(1401, HC_DIM, 0.4),
    }
}

// Adiciona uma matriz F32 com forma Core `[rows, cols]` (dims GGUF invertidas).
fn add_matrix(
    builder: ModelBuilder,
    name: &str,
    values: &[f32],
    rows: usize,
    cols: usize,
) -> ModelBuilder {
    assert_eq!(values.len(), rows * cols);
    builder.tensor(name, &[cols as u64, rows as u64], 0, &f32_bytes(values))
}

// Aplica os metadados mantendo-se na ordem do vetor.
fn apply_meta(mut builder: ModelBuilder, meta: &[Meta]) -> ModelBuilder {
    for item in meta {
        builder = match item {
            Meta::U32(key, value) => builder.meta_u32(key, *value),
            Meta::F32(key, value) => builder.meta_f32(key, *value),
            Meta::Str(key, value) => builder.meta_str(key, value),
            Meta::BoolArray(key, values) => builder.meta_bools(key, values),
            Meta::I32Array(key, values) => builder.meta_i32_array(key, values),
            Meta::U64Array(key, values) => builder.meta_u64_array(key, values),
        };
    }
    builder
}

// Registra os tensores F32 da camada QSA (atenção completa + indexador).
fn add_qsa_tensors(builder: ModelBuilder, layer: usize) -> ModelBuilder {
    let head_dim = 8usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let idx_heads = 1usize;
    let idx_dim = 4usize;
    let base = 4000 + layer as u64 * 100;
    let q = pseudo_values(base, 2 * head_dim * n_heads * N_EMBD, 0.2);
    let k = pseudo_values(base + 10, n_kv * head_dim * N_EMBD, 0.2);
    let v = pseudo_values(base + 20, n_kv * head_dim * N_EMBD, 0.2);
    let q_norm: Vec<f32> = pseudo_values(base + 30, head_dim, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let k_norm: Vec<f32> = pseudo_values(base + 31, head_dim, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let output = pseudo_values(base + 40, N_EMBD * n_heads * head_dim, 0.2);
    let idx_q = pseudo_values(base + 50, idx_heads * idx_dim * N_EMBD, 0.2);
    let idx_k = pseudo_values(base + 60, idx_dim * N_EMBD, 0.2);
    let idx_q_norm: Vec<f32> = pseudo_values(base + 70, idx_dim, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let idx_k_norm: Vec<f32> = pseudo_values(base + 71, idx_dim, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let prefix = format!("blk.{layer}");
    let builder = add_matrix(
        builder,
        &format!("{prefix}.attn_q.weight"),
        &q,
        2 * head_dim * n_heads,
        N_EMBD,
    );
    let builder = add_matrix(
        builder,
        &format!("{prefix}.attn_k.weight"),
        &k,
        n_kv * head_dim,
        N_EMBD,
    );
    let builder = add_matrix(
        builder,
        &format!("{prefix}.attn_v.weight"),
        &v,
        n_kv * head_dim,
        N_EMBD,
    );
    let builder = builder.tensor(
        &format!("{prefix}.attn_q_norm.weight"),
        &[head_dim as u64],
        0,
        &f32_bytes(&q_norm),
    );
    let builder = builder.tensor(
        &format!("{prefix}.attn_k_norm.weight"),
        &[head_dim as u64],
        0,
        &f32_bytes(&k_norm),
    );
    let builder = add_matrix(
        builder,
        &format!("{prefix}.attn_output.weight"),
        &output,
        N_EMBD,
        n_heads * head_dim,
    );
    let builder = add_matrix(
        builder,
        &format!("{prefix}.indexer.q_proj.weight"),
        &idx_q,
        idx_heads * idx_dim,
        N_EMBD,
    );
    let builder = add_matrix(
        builder,
        &format!("{prefix}.indexer.k_proj.weight"),
        &idx_k,
        idx_dim,
        N_EMBD,
    );
    let builder = builder.tensor(
        &format!("{prefix}.indexer.q_norm.weight"),
        &[idx_dim as u64],
        0,
        &f32_bytes(&idx_q_norm),
    );
    builder.tensor(
        &format!("{prefix}.indexer.k_norm.weight"),
        &[idx_dim as u64],
        0,
        &f32_bytes(&idx_k_norm),
    )
}

// Registra os tensores F32 da camada de atenção linear (delta net).
fn add_delta_tensors(builder: ModelBuilder, layer: usize) -> ModelBuilder {
    let head_dim = 4usize;
    let conv_kernel = 4usize;
    let n_k_heads = 1usize;
    let n_v_heads = 2usize;
    let key_dim = head_dim * n_k_heads;
    let value_dim = head_dim * n_v_heads;
    let channels = 2 * key_dim + value_dim;
    let base = 6000 + layer as u64 * 100;
    let qkv_gate = pseudo_values(base, (channels + value_dim) * N_EMBD, 0.2);
    let beta_alpha = pseudo_values(base + 10, 2 * n_v_heads * N_EMBD, 0.2);
    let conv = pseudo_values(base + 20, channels * conv_kernel, 0.2);
    let dt = pseudo_values(base + 30, n_v_heads, 0.1);
    let ssm_a: Vec<f32> = pseudo_values(base + 40, n_v_heads, 0.2)
        .into_iter()
        .map(|value| -(1.0 + value.abs()))
        .collect();
    let norm: Vec<f32> = pseudo_values(base + 50, head_dim, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let output = pseudo_values(base + 60, N_EMBD * value_dim, 0.2);
    let prefix = format!("blk.{layer}");
    let builder = add_matrix(
        builder,
        &format!("{prefix}.attn_qkv_gate.weight"),
        &qkv_gate,
        channels + value_dim,
        N_EMBD,
    );
    let builder = add_matrix(
        builder,
        &format!("{prefix}.ssm_beta_alpha.weight"),
        &beta_alpha,
        2 * n_v_heads,
        N_EMBD,
    );
    let builder = builder.tensor(
        &format!("{prefix}.ssm_conv1d.weight"),
        &[conv_kernel as u64, channels as u64],
        0,
        &f32_bytes(&conv),
    );
    let builder = builder.tensor(
        &format!("{prefix}.ssm_dt.bias"),
        &[n_v_heads as u64],
        0,
        &f32_bytes(&dt),
    );
    let builder = builder.tensor(
        &format!("{prefix}.ssm_a"),
        &[n_v_heads as u64],
        0,
        &f32_bytes(&ssm_a),
    );
    let builder = builder.tensor(
        &format!("{prefix}.ssm_norm.weight"),
        &[head_dim as u64],
        0,
        &f32_bytes(&norm),
    );
    add_matrix(
        builder,
        &format!("{prefix}.ssm_out.weight"),
        &output,
        N_EMBD,
        value_dim,
    )
}

// Registra os tensores F32 da camada PLE (projeções, normas, conv e tabela).
fn add_ple_tensors(builder: ModelBuilder, layer: usize) -> ModelBuilder {
    let head_dim = N_EMBD;
    let n_heads = 1usize;
    let ngram = 2usize;
    let conv_kernel = 2usize;
    let rows = 10u64;
    let eos: u32 = 1;
    let base = 8000 + layer as u64 * 100;
    let key = pseudo_values(base, HC_DIM * N_EMBD, 0.2);
    let value = pseudo_values(base + 10, N_EMBD * N_EMBD, 0.2);
    let norm_key: Vec<f32> = pseudo_values(base + 20, HC_DIM, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let norm_query: Vec<f32> = pseudo_values(base + 30, HC_DIM, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let norm_conv: Vec<f32> = pseudo_values(base + 40, HC_DIM, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let conv = pseudo_values(base + 50, HC_DIM * conv_kernel, 0.2);
    let table = pseudo_values(base + 60, rows as usize * head_dim, 0.4);
    let prefix = format!("blk.{layer}");
    let builder = add_matrix(
        builder,
        &format!("{prefix}.ple_key.weight"),
        &key,
        HC_DIM,
        N_EMBD,
    );
    let builder = add_matrix(
        builder,
        &format!("{prefix}.ple_value.weight"),
        &value,
        N_EMBD,
        N_EMBD,
    );
    let builder = builder.tensor(
        &format!("{prefix}.ple_norm_key.weight"),
        &[N_EMBD as u64, HC as u64],
        0,
        &f32_bytes(&norm_key),
    );
    let builder = builder.tensor(
        &format!("{prefix}.ple_norm_query.weight"),
        &[N_EMBD as u64, HC as u64],
        0,
        &f32_bytes(&norm_query),
    );
    let builder = builder.tensor(
        &format!("{prefix}.ple_norm_conv.weight"),
        &[N_EMBD as u64, HC as u64],
        0,
        &f32_bytes(&norm_conv),
    );
    let builder = builder.tensor(
        &format!("{prefix}.ple_conv1d.weight"),
        &[conv_kernel as u64, 1, HC_DIM as u64],
        0,
        &f32_bytes(&conv),
    );
    let builder = builder.tensor(
        "per_layer_token_embd.weight",
        &[head_dim as u64, rows],
        0,
        &f32_bytes(&table),
    );
    debug_assert_eq!((n_heads, ngram, eos), (1, 2, 1));
    builder
}

// Quantiza `values` (múltiplo de 32) em blocos Q8_0.
fn q8_0_bytes(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % q8_0::BLOCK_VALUES, 0);
    let mut bytes = vec![0u8; values.len() / q8_0::BLOCK_VALUES * q8_0::BLOCK_BYTES];
    q8_0::quantize_row(values, &mut bytes).expect("quantizar Q8_0");
    bytes
}

// Registra os tensores da FFN MoE: roteador e compartilhado em F32 e as pilhas
// de especialistas em Q8_0 (o carregador exige tipo quantizado).
fn add_moe_tensors(builder: ModelBuilder, layer: usize) -> ModelBuilder {
    let base = 8000 + layer as u64 * 100;
    let prefix = format!("blk.{layer}");
    let router = pseudo_values(base, N_EXPERT * N_EMBD, 0.2);
    let mut gate = Vec::new();
    let mut up = Vec::new();
    let mut down = Vec::new();
    for expert in 0..N_EXPERT {
        let seed = base + 10 + expert as u64 * 5;
        gate.extend_from_slice(&q8_0_bytes(&pseudo_values(seed, EXPERT_FF * N_EMBD, 0.2)));
        up.extend_from_slice(&q8_0_bytes(&pseudo_values(
            seed + 1,
            EXPERT_FF * N_EMBD,
            0.2,
        )));
        down.extend_from_slice(&q8_0_bytes(&pseudo_values(
            seed + 2,
            N_EMBD * EXPERT_FF,
            0.2,
        )));
    }
    let gate_inp = pseudo_values(base + 40, N_EMBD, 0.2);
    let builder = add_matrix(
        builder,
        &format!("{prefix}.ffn_gate_inp.weight"),
        &router,
        N_EXPERT,
        N_EMBD,
    );
    let builder = add_expert_stack(
        builder,
        &format!("{prefix}.ffn_gate_exps.weight"),
        EXPERT_FF,
        N_EMBD,
        &gate,
    );
    let builder = add_expert_stack(
        builder,
        &format!("{prefix}.ffn_up_exps.weight"),
        EXPERT_FF,
        N_EMBD,
        &up,
    );
    let builder = add_expert_stack(
        builder,
        &format!("{prefix}.ffn_down_exps.weight"),
        N_EMBD,
        EXPERT_FF,
        &down,
    );
    let builder = builder.tensor(
        &format!("{prefix}.ffn_gate_inp_shexp.weight"),
        &[N_EMBD as u64],
        0,
        &f32_bytes(&gate_inp),
    );
    let builder = add_matrix(
        builder,
        &format!("{prefix}.ffn_gate_shexp.weight"),
        &pseudo_values(base + 41, SHARED_FF * N_EMBD, 0.2),
        SHARED_FF,
        N_EMBD,
    );
    let builder = add_matrix(
        builder,
        &format!("{prefix}.ffn_up_shexp.weight"),
        &pseudo_values(base + 42, SHARED_FF * N_EMBD, 0.2),
        SHARED_FF,
        N_EMBD,
    );
    add_matrix(
        builder,
        &format!("{prefix}.ffn_down_shexp.weight"),
        &pseudo_values(base + 43, N_EMBD * SHARED_FF, 0.2),
        N_EMBD,
        SHARED_FF,
    )
}

// Registra uma pilha 3D de especialistas Q8_0 de forma Core `[rows, cols]`.
fn add_expert_stack(
    builder: ModelBuilder,
    name: &str,
    rows: usize,
    cols: usize,
    payload: &[u8],
) -> ModelBuilder {
    builder.tensor(
        name,
        &[cols as u64, rows as u64, N_EXPERT as u64],
        GGML_TYPE_Q8_0,
        payload,
    )
}

// Registra os tensores extras do bloco MTP (`eh_proj`, normas e cabeça HC).
fn add_mtp_tensors(builder: ModelBuilder, layer: usize, head: &MixData) -> ModelBuilder {
    let base = 9000 + layer as u64 * 100;
    let eh_proj = pseudo_values(base, N_EMBD * 2 * N_EMBD, 0.2);
    let enorm: Vec<f32> = pseudo_values(base + 10, N_EMBD, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let hnorm: Vec<f32> = pseudo_values(base + 11, HC_DIM, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let builder = add_matrix(
        builder,
        &format!("blk.{layer}.nextn.eh_proj.weight"),
        &eh_proj,
        N_EMBD,
        2 * N_EMBD,
    );
    let builder = builder.tensor(
        &format!("blk.{layer}.nextn.enorm.weight"),
        &[N_EMBD as u64],
        0,
        &f32_bytes(&enorm),
    );
    let builder = builder.tensor(
        &format!("blk.{layer}.nextn.hnorm.weight"),
        &[HC_DIM as u64],
        0,
        &f32_bytes(&hnorm),
    );
    add_mixer(builder, &format!("blk.{layer}.nextn.hc_head"), head, 0)
}

// Registra os tensores HC de um prefixo (`blk.N.hc_attn`, `output_hc`).
fn add_mixer(
    builder: ModelBuilder,
    prefix: &str,
    data: &MixData,
    inject_rows: usize,
) -> ModelBuilder {
    let builder = builder.tensor(
        &format!("{prefix}_norm.weight"),
        &[HC_DIM as u64],
        0,
        &f32_bytes(&data.norm),
    );
    let builder = if inject_rows == 0 {
        add_matrix(
            builder,
            &format!("{prefix}_down.weight"),
            &data.down,
            LOW_RANK,
            HC_DIM,
        )
    } else {
        add_matrix(
            builder,
            &format!("{prefix}_down_inject.weight"),
            &data.down,
            LOW_RANK + HC,
            HC_DIM,
        )
    };
    add_matrix(
        builder,
        &format!("{prefix}_up.weight"),
        &data.up,
        HC_DIM,
        LOW_RANK,
    )
}

/// Monta o GGUF sintético e devolve o arquivo temporário e o [`GgufSet`].
pub fn build_set(meta: &[Meta], syn: &Synthetic) -> (tempfile::NamedTempFile, GgufSet) {
    let mut builder = apply_meta(ModelBuilder::new(), meta);
    builder = add_matrix(
        builder,
        "token_embd.weight",
        &syn.embedding,
        N_VOCAB,
        N_EMBD,
    );
    builder = add_matrix(builder, "output.weight", &syn.output, N_VOCAB, N_EMBD);
    builder = add_mixer(builder, "output_hc", &syn.head, 0);
    for (index, layer) in syn.layers.iter().enumerate() {
        builder = add_mixer(builder, &format!("blk.{index}.hc_attn"), &layer.attn, HC);
        builder = add_mixer(builder, &format!("blk.{index}.hc_ffn"), &layer.ffn, HC);
    }
    let mtp_attn = MixData {
        norm: pseudo_values(1300, HC_DIM, 0.3)
            .into_iter()
            .map(|value| 1.0 + value)
            .collect(),
        down: pseudo_values(1301, (LOW_RANK + HC) * HC_DIM, 0.2),
        up: pseudo_values(1302, HC_DIM * LOW_RANK, 0.2),
    };
    let mtp_ffn = MixData {
        norm: pseudo_values(1350, HC_DIM, 0.3)
            .into_iter()
            .map(|value| 1.0 + value)
            .collect(),
        down: pseudo_values(1351, (LOW_RANK + HC) * HC_DIM, 0.2),
        up: pseudo_values(1352, HC_DIM * LOW_RANK, 0.2),
    };
    builder = add_mixer(builder, &format!("blk.{N_LAYERS}.hc_attn"), &mtp_attn, HC);
    builder = add_mixer(builder, &format!("blk.{N_LAYERS}.hc_ffn"), &mtp_ffn, HC);
    // A camada 1 é a atenção completa no GGUF sintético; 0, 2 e 3 são lineares.
    builder = add_qsa_tensors(builder, 1);
    builder = add_qsa_tensors(builder, N_LAYERS);
    for layer in [0usize, 2, 3] {
        builder = add_delta_tensors(builder, layer);
    }
    // O PLE é declarado na camada 0 (linear) pelos metadados válidos.
    builder = add_ple_tensors(builder, 0);
    for layer in 0..=N_LAYERS {
        builder = add_moe_tensors(builder, layer);
    }
    builder = add_mtp_tensors(builder, N_LAYERS, &syn.mtp_head);
    let file = write_temp(&builder.build());
    let set = GgufSet::open(file.path()).expect("abrir GGUF sintético");
    (file, set)
}
