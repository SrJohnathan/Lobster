//! Diagnóstico opt-in da camada QSA real (camada 3) no plano Vulkan contra o
//! CPU, etapa por etapa, e do passo completo por camada após um prefill.
//!
//! Requer `LOBSTER_QWEN4_SHARD1` e Vulkan; execute com
//! `LOBSTER_QWEN4_SHARD1=<shard1> cargo test -p lobster-llm-models --release --lib qsa_plano_real -- --ignored --nocapture`.

use std::path::PathBuf;

use lobster_core_backend::{Backend, DevicePlan, DeviceTensorId};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufSet;

use super::super::blocks::AttentionWeights;
use super::super::device_forward::{self, qsa_plan};
use super::super::qsa::QsaLayer;
use super::super::{Qwen4Cache, Qwen4Model, Qwen4Workspace};
use crate::KvCacheDtype;

// Caminho do primeiro shard indicado pela variável de ambiente.
fn shard1_path() -> PathBuf {
    std::env::var_os("LOBSTER_QWEN4_SHARD1")
        .map(PathBuf::from)
        .expect("defina LOBSTER_QWEN4_SHARD1 com o primeiro shard")
}

// Maior diferença absoluta entre dois vetores.
fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "tamanho divergente");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// Maior magnitude de um vetor.
fn max_mag(a: &[f32]) -> f32 {
    a.iter().map(|x| x.abs()).fold(0.0f32, f32::max)
}

// Compara plano x CPU, imprime a linha de diagnóstico e devolve a diferença.
fn relatorio(nome: &str, plano: &[f32], referencia: &[f32]) -> f32 {
    let dif = max_abs(plano, referencia);
    let mag = max_mag(referencia);
    let rel = if mag > 0.0 { dif / mag } else { dif };
    let bits = plano
        .iter()
        .zip(referencia)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "  {nome:<14} dif {dif:.3e} | max|ref| {mag:.3e} | rel {rel:.3e} | bits dif {bits}/{}",
        plano.len()
    );
    dif
}

// Vetor pseudoaleatório determinístico em `[-scale, scale]`.
fn pseudo(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut estado = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    (0..n)
        .map(|_| {
            estado = estado
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((estado >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
            x * scale
        })
        .collect()
}

// Produto matriz-vetor no CPU.
fn mat_vec_cpu(cpu: &CpuBackend, weight: &Tensor, input: &[f32], rows: usize) -> Vec<f32> {
    let input_t = Tensor::from_f32(Shape::new(vec![input.len()]), input.to_vec()).expect("host");
    let mut out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    cpu.mat_vec(weight, &input_t, &mut out)
        .expect("mat_vec cpu");
    out.as_f32().expect("F32").to_vec()
}

// Executa `plan.mat_vec(weight, input)` no plano e devolve a saída F32.
fn mat_vec_plano(gpu: &VulkanBackend, weight: &Tensor, input: &[f32], rows: usize) -> Vec<f32> {
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = device_forward::alloc(&mut *plan, &[input.len()]).expect("alloc entrada");
    device_forward::upload_f32(&mut *plan, input_id, &[input.len()], input).expect("upload");
    let out_id = device_forward::alloc(&mut *plan, &[rows]).expect("alloc saída");
    plan.mat_vec(weight, input_id, out_id)
        .expect("mat_vec plano");
    plan.request_readback(out_id).expect("rb");
    plan.commit().expect("commit");
    let mut out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    plan.read_output(out_id, &mut out).expect("ler");
    out.as_f32().expect("F32").to_vec()
}

// Lê um tensor F32 do plano após o commit.
fn ler(plan: &mut dyn DevicePlan, id: DeviceTensorId, len: usize) -> Vec<f32> {
    let mut buf = Tensor::zeros_f32(Shape::new(vec![len])).expect("buf");
    plan.read_output(id, &mut buf).expect("ler");
    buf.as_f32().expect("F32").to_vec()
}

// Camada QSA do modelo real.
fn camada_qsa(model: &Qwen4Model, index: usize) -> &QsaLayer {
    match &model.weights.blocks[index].attn {
        AttentionWeights::Qsa(layer) => layer,
        AttentionWeights::Delta(_) => panic!("camada {index} deveria ser QSA"),
    }
}

// Gera a tabela Neox `[cos, sin]` na posição dada (cópia do `qsa_plan`).
fn neox_table(rope_dim: usize, theta: f32, position: usize) -> Vec<f32> {
    let half = rope_dim / 2;
    let theta_scale = theta.powf(-2.0 / rope_dim as f32);
    let mut current = position as f32;
    let mut factors = vec![0.0f32; rope_dim];
    for i in 0..half {
        let (sin, cos) = current.sin_cos();
        factors[i] = cos;
        factors[half + i] = sin;
        current *= theta_scale;
    }
    factors
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn projecoes_qsa_reais_no_plano_batem_com_cpu() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config();
    let layer = camada_qsa(&model, 3);
    let n_embd = config.n_embd;
    let cpu = CpuBackend::with_threads(4).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    let casos: Vec<(&str, &Tensor, usize, usize)> = vec![
        (
            "attn_q",
            &layer.q,
            2 * layer.head_dim * layer.n_heads,
            n_embd,
        ),
        (
            "attn_k",
            &layer.k,
            layer.n_kv_heads * layer.head_dim,
            n_embd,
        ),
        (
            "attn_v",
            &layer.v,
            layer.n_kv_heads * layer.head_dim,
            n_embd,
        ),
        (
            "attn_output",
            &layer.output,
            layer.n_embd,
            layer.n_heads * layer.head_dim,
        ),
        (
            "indexer.q",
            layer.indexer.q_proj(),
            layer.indexer.n_heads() * layer.indexer.dim(),
            n_embd,
        ),
        (
            "indexer.k",
            layer.indexer.k_proj(),
            layer.indexer.dim(),
            n_embd,
        ),
    ];
    for (nome, peso, rows, cols) in casos {
        let input = pseudo(cols, 42, 1.5);
        let esperado = mat_vec_cpu(&cpu, peso, &input, rows);
        let obtido = mat_vec_plano(&gpu, peso, &input, rows);
        println!(
            "{nome}: dtype {:?} forma {:?}",
            peso.dtype(),
            peso.shape().dims()
        );
        let dif = relatorio(nome, &obtido, &esperado);
        if peso.dtype() == lobster_core_tensor::DType::Q8_0 {
            assert_eq!(dif, 0.0, "{nome}: peso Q8_0 deve bater bit a bit");
        } else {
            assert!(
                dif <= 1e-5,
                "{nome}: diferença densa F16 acima do esperado ({dif})"
            );
        }
    }
}

// Referência CPU da consulta do indexador (RMSNorm por cabeça + RoPE Neox).
fn consulta_indexador_cpu(
    layer: &QsaLayer,
    cpu: &CpuBackend,
    input: &[f32],
    position: usize,
) -> Vec<f32> {
    use super::super::math;
    let dim = layer.indexer.dim();
    let heads = layer.indexer.n_heads();
    let mut query = mat_vec_cpu(cpu, layer.indexer.q_proj(), input, heads * dim);
    let q_norm = layer.indexer.q_norm_tensor().as_f32().expect("F32");
    math::rms_norm_heads_in_place(&mut query, dim, q_norm, layer.indexer.rms_epsilon());
    for head in query.chunks_exact_mut(dim) {
        math::rope_neox(
            head,
            dim,
            layer.indexer.rope_dim(),
            position,
            layer.indexer.theta(),
        );
    }
    query
}

// Referência CPU das pontuações dos blocos completos a partir das chaves cruas.
fn pontuacoes_cpu(
    layer: &QsaLayer,
    cache: &mut Qwen4Cache,
    query: &[f32],
    blocks: usize,
) -> Vec<f32> {
    use super::super::math;
    let dim = layer.indexer.dim();
    let kpool = layer.indexer.kpool();
    let heads = layer.indexer.n_heads();
    let raw_all = cache
        .qsa_mut(layer.layer())
        .expect("cache qsa")
        .raw_values();
    let k_norm = layer.indexer.k_norm_tensor().as_f32().expect("F32");
    let scale = 1.0 / (dim as f32).sqrt();
    let mut out = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let mut pooled = vec![0.0f32; dim];
        for member in 0..kpool {
            let base = (block * kpool + member) * dim;
            for (slot, &value) in pooled.iter_mut().zip(&raw_all[base..base + dim]) {
                *slot += value;
            }
        }
        let inv = 1.0 / kpool as f32;
        for value in &mut pooled {
            *value *= inv;
        }
        let mut normed = vec![0.0f32; dim];
        math::rms_norm_into(&pooled, k_norm, layer.indexer.rms_epsilon(), &mut normed);
        math::rope_neox(
            &mut normed,
            dim,
            layer.indexer.rope_dim(),
            block * kpool,
            layer.indexer.theta(),
        );
        let mut score = 0.0f32;
        for head in 0..heads {
            let qh = &query[head * dim..(head + 1) * dim];
            let dot: f32 = qh.iter().zip(&normed).map(|(a, b)| a * b).sum();
            score += dot.max(0.0) * scale;
        }
        out.push(score);
    }
    out
}

// Executa um token da camada QSA no plano com leitura de cada etapa,
// comparando com as contas do CPU.
fn diagnostica_posicao(
    layer: &QsaLayer,
    cpu: &CpuBackend,
    gpu: &VulkanBackend,
    cache_cpu: &mut Qwen4Cache,
    cache_plan: &mut Qwen4Cache,
    input: &[f32],
    position: usize,
) {
    use super::super::{math, simd};
    let capacity = cache_cpu.capacity();
    let n_embd = layer.n_embd;
    let n_heads = layer.n_heads;
    let head_dim = layer.head_dim;
    let n_kv = layer.n_kv_heads;
    let kv_rows = n_kv * head_dim;
    let dim = layer.indexer.dim();
    let kpool = layer.indexer.kpool();
    let idx_heads = layer.indexer.n_heads();
    let head_bytes = head_dim * 4;

    let saida_cpu = layer.forward_token(cpu, input, cache_cpu).expect("qsa cpu");
    let q_full_cpu = mat_vec_cpu(cpu, &layer.q, input, 2 * head_dim * n_heads);
    let k_raw_cpu = mat_vec_cpu(cpu, &layer.k, input, kv_rows);
    let v_cpu = mat_vec_cpu(cpu, &layer.v, input, kv_rows);
    let mut q_cpu = vec![0.0f32; n_heads * head_dim];
    let mut gate_cpu = vec![0.0f32; n_heads * head_dim];
    for head in 0..n_heads {
        let source = head * 2 * head_dim;
        q_cpu[head * head_dim..(head + 1) * head_dim]
            .copy_from_slice(&q_full_cpu[source..source + head_dim]);
        gate_cpu[head * head_dim..(head + 1) * head_dim]
            .copy_from_slice(&q_full_cpu[source + head_dim..source + 2 * head_dim]);
    }
    let mut q_norm_cpu = q_cpu.clone();
    math::rms_norm_heads_in_place(&mut q_norm_cpu, head_dim, &layer.q_norm, layer.rms_epsilon);
    let mut k_norm_cpu = k_raw_cpu.clone();
    math::rms_norm_heads_in_place(&mut k_norm_cpu, head_dim, &layer.k_norm, layer.rms_epsilon);
    let mut q_rope_cpu = q_norm_cpu.clone();
    math::rope_imrope(
        &mut q_rope_cpu,
        head_dim,
        layer.rope_dim,
        layer.rope_sections,
        [position; 4],
        layer.rope_theta,
    );
    let mut k_rope_cpu = k_norm_cpu.clone();
    math::rope_imrope(
        &mut k_rope_cpu,
        head_dim,
        layer.rope_dim,
        layer.rope_sections,
        [position; 4],
        layer.rope_theta,
    );
    let raw_key_cpu = mat_vec_cpu(cpu, layer.indexer.k_proj(), input, dim);
    let blocks = (position + 1) / kpool;
    let idx_query_cpu = consulta_indexador_cpu(layer, cpu, input, position);
    let scores_cpu = if blocks > 0 {
        pontuacoes_cpu(layer, cache_cpu, &idx_query_cpu, blocks)
    } else {
        Vec::new()
    };

    // Plano: primeira submissão com leitura de todas as etapas.
    let cache_id = cache_plan.device_id();
    let upload_state = !cache_plan.qsa_layer_on_device(layer.layer());
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let mixed = device_forward::alloc(&mut *plan, &[n_embd]).expect("alloc");
    device_forward::upload_f32(&mut *plan, mixed, &[n_embd], input).expect("upload");
    let (keys, values, raw, pooled) = {
        let layer_cache = cache_plan.qsa_mut(layer.layer()).expect("cache qsa");
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (raw_values, pooled_values) = if upload_state {
            (layer_cache.raw_values(), layer_cache.pooled_values())
        } else {
            (Vec::new(), Vec::new())
        };
        plan.attach_qsa_state(
            cache_id,
            layer.layer(),
            keys_t,
            values_t,
            &raw_values,
            &pooled_values,
            layer_cache.indexer_dim(),
            layer_cache.kpool(),
            if upload_state { position } else { 0 },
            upload_state,
        )
        .expect("attach")
    };
    let q_full = device_forward::alloc(&mut *plan, &[2 * head_dim * n_heads]).expect("alloc");
    plan.mat_vec(&layer.q, mixed, q_full).expect("q");
    let k = device_forward::alloc(&mut *plan, &[kv_rows]).expect("alloc");
    plan.mat_vec(&layer.k, mixed, k).expect("k");
    let v = device_forward::alloc(&mut *plan, &[kv_rows]).expect("alloc");
    plan.mat_vec(&layer.v, mixed, v).expect("v");
    let q = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
    plan.copy_rows(q_full, 0, 2 * head_bytes, q, 0, head_bytes, n_heads)
        .expect("copia q");
    let gate = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
    plan.copy_rows(
        q_full,
        head_bytes,
        2 * head_bytes,
        gate,
        0,
        head_bytes,
        n_heads,
    )
    .expect("copia gate");
    plan.reshape(k, Shape::new(vec![n_kv, head_dim]))
        .expect("reshape k");
    plan.rms_norm_heads(q, &layer.q_norm_tensor, head_dim, layer.rms_epsilon, q)
        .expect("norm q");
    plan.rms_norm_heads(k, &layer.k_norm_tensor, head_dim, layer.rms_epsilon, k)
        .expect("norm k");
    let q_norm = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
    plan.copy_region(q, 0, q_norm, 0, n_heads * head_bytes)
        .expect("snap q_norm");
    let k_norm = device_forward::alloc(&mut *plan, &[kv_rows]).expect("alloc");
    plan.copy_region(k, 0, k_norm, 0, kv_rows * 4)
        .expect("snap k_norm");
    let table = super::super::qsa::imrope_table(
        layer.rope_dim,
        layer.rope_sections,
        [position; 4],
        layer.rope_theta,
    )
    .expect("tabela imrope");
    let table_id = device_forward::alloc(&mut *plan, &[1, layer.rope_dim]).expect("alloc");
    device_forward::upload_f32(&mut *plan, table_id, &[1, layer.rope_dim], &table)
        .expect("upload tabela");
    plan.rope_table_partial(q, table_id, layer.rope_dim)
        .expect("rope q");
    plan.rope_table_partial(k, table_id, layer.rope_dim)
        .expect("rope k");
    plan.kv_write_q4_0(keys, values, k, v, n_kv, head_dim, capacity, position)
        .expect("kv write");
    let raw_key = device_forward::alloc(&mut *plan, &[dim]).expect("alloc");
    plan.mat_vec(layer.indexer.k_proj(), mixed, raw_key)
        .expect("k_proj");
    plan.copy_region(raw_key, 0, raw, position * dim * 4, dim * 4)
        .expect("copia raw");
    if (position + 1) % kpool == 0 {
        let block = position / kpool;
        let first = block * kpool;
        let factors = neox_table(layer.indexer.rope_dim(), layer.indexer.theta(), first);
        let table_id =
            device_forward::alloc(&mut *plan, &[layer.indexer.rope_dim()]).expect("alloc");
        device_forward::upload_f32(&mut *plan, table_id, &[layer.indexer.rope_dim()], &factors)
            .expect("upload");
        plan.indexer_pool(
            raw,
            layer.indexer.k_norm_tensor(),
            table_id,
            pooled,
            dim,
            kpool,
            first,
            block,
            layer.indexer.rope_dim(),
            layer.indexer.rms_epsilon(),
        )
        .expect("pool");
    }
    let (idx_query, scores) = if blocks > 0 {
        let query = device_forward::alloc(&mut *plan, &[idx_heads * dim]).expect("alloc");
        plan.mat_vec(layer.indexer.q_proj(), mixed, query)
            .expect("q_proj");
        plan.reshape(query, Shape::new(vec![idx_heads, dim]))
            .expect("reshape query");
        plan.rms_norm_heads(
            query,
            layer.indexer.q_norm_tensor(),
            dim,
            layer.indexer.rms_epsilon(),
            query,
        )
        .expect("norm query");
        let factors = neox_table(layer.indexer.rope_dim(), layer.indexer.theta(), position);
        let table_id =
            device_forward::alloc(&mut *plan, &[1, layer.indexer.rope_dim()]).expect("alloc");
        device_forward::upload_f32(
            &mut *plan,
            table_id,
            &[1, layer.indexer.rope_dim()],
            &factors,
        )
        .expect("upload");
        plan.rope_table_partial(query, table_id, layer.indexer.rope_dim())
            .expect("rope query");
        let scores = device_forward::alloc(&mut *plan, &[blocks]).expect("alloc");
        let scale = 1.0 / (dim as f32).sqrt();
        plan.indexer_score(query, pooled, idx_heads, dim, blocks, scale, scores)
            .expect("score");
        (Some(query), Some(scores))
    } else {
        (None, None)
    };
    let mut alvos = vec![
        ("q_full", q_full, 2 * head_dim * n_heads),
        ("q_rope", q, n_heads * head_dim),
        ("gate", gate, n_heads * head_dim),
        ("v", v, kv_rows),
        ("q_norm", q_norm, n_heads * head_dim),
        ("k_norm", k_norm, kv_rows),
        ("k_rope", k, kv_rows),
        ("raw_key", raw_key, dim),
    ];
    if let Some(query) = idx_query {
        alvos.push(("idx_query", query, idx_heads * dim));
    }
    if let Some(scores) = scores {
        alvos.push(("scores", scores, blocks));
    }
    for &(_, id, _) in &alvos {
        plan.request_readback(id).expect("rb");
    }
    plan.commit().expect("commit");
    println!("posição {position} (upload {upload_state}):");
    let mut scores_plano = Vec::new();
    for &(nome, id, len) in &alvos {
        let obtido = ler(&mut *plan, id, len);
        let esperado: Vec<f32> = match nome {
            "q_full" => q_full_cpu.clone(),
            "q_rope" => q_rope_cpu.clone(),
            "gate" => gate_cpu.clone(),
            "v" => v_cpu.clone(),
            "q_norm" => q_norm_cpu.clone(),
            "k_norm" => k_norm_cpu.clone(),
            "k_rope" => k_rope_cpu.clone(),
            "raw_key" => raw_key_cpu.clone(),
            "idx_query" => idx_query_cpu.clone(),
            "scores" => scores_cpu.clone(),
            _ => unreachable!(),
        };
        if nome == "scores" {
            scores_plano = obtido.clone();
        }
        relatorio(nome, &obtido, &esperado);
    }
    drop(plan);

    // Segunda submissão: atenção nas células escolhidas, gate e saída.
    let cells = qsa_plan::select_cells(&scores_plano, layer.indexer.top_blocks(), kpool, position);
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys, values) = {
        let layer_cache = cache_plan.qsa_mut(layer.layer()).expect("cache qsa");
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (keys_id, values_id, _, _) = plan
            .attach_qsa_state(
                cache_id,
                layer.layer(),
                keys_t,
                values_t,
                &[],
                &[],
                layer_cache.indexer_dim(),
                layer_cache.kpool(),
                0,
                false,
            )
            .expect("reuso");
        (keys_id, values_id)
    };
    let query_id = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
    device_forward::upload_f32(&mut *plan, query_id, &[n_heads, head_dim], &q_rope_cpu)
        .expect("upload q");
    let gate_id = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
    device_forward::upload_f32(&mut *plan, gate_id, &[n_heads, head_dim], &gate_cpu)
        .expect("upload gate");
    let cells_id = device_forward::alloc(&mut *plan, &[cells.len()]).expect("alloc");
    let mut cell_bytes = Vec::with_capacity(cells.len() * 4);
    for &cell in &cells {
        cell_bytes.extend_from_slice(&(cell as u32).to_le_bytes());
    }
    plan.upload_region_bytes(cells_id, 0, &cell_bytes)
        .expect("células");
    let attended = device_forward::alloc(&mut *plan, &[n_heads * head_dim]).expect("alloc");
    let scale = 1.0 / (head_dim as f32).sqrt();
    plan.attention_selected_q4_0(
        query_id, keys, values, cells_id, n_heads, n_kv, head_dim, capacity, scale, attended,
    )
    .expect("atenção");
    let gated = device_forward::alloc(&mut *plan, &[n_heads * head_dim]).expect("alloc");
    plan.sigmoid_mul(attended, gate_id, gated).expect("gate");
    let out = device_forward::alloc(&mut *plan, &[n_embd]).expect("alloc");
    plan.mat_vec(&layer.output, gated, out).expect("output");
    for id in [attended, gated, out] {
        plan.request_readback(id).expect("rb");
    }
    plan.commit().expect("commit");
    let attended_plano = ler(&mut *plan, attended, n_heads * head_dim);
    let gated_plano = ler(&mut *plan, gated, n_heads * head_dim);
    let out_plano = ler(&mut *plan, out, n_embd);
    drop(plan);
    println!(
        "  células: {} escolhidas (primeiras {:?})",
        cells.len(),
        &cells[..cells.len().min(8)]
    );
    // Referência CPU da atenção selecionada sobre o cache já escrito.
    let (keys_f32, values_f32) = {
        let layer_cache = cache_cpu.qsa_mut(layer.layer()).expect("cache qsa");
        let keys = layer_cache.keys().into_owned();
        let values = layer_cache.values().into_owned();
        (
            keys.as_f32().expect("F32").to_vec(),
            values.as_f32().expect("F32").to_vec(),
        )
    };
    let mut attended_cpu = vec![0.0f32; n_heads * head_dim];
    let mut scores_buf = vec![0.0f32; cells.len()];
    let scale_attn = 1.0 / (head_dim as f32).sqrt();
    if simd::available() {
        // SAFETY: AVX2 detectado, head_dim múltiplo de 8 e células válidas.
        unsafe {
            simd::selected_attention(
                &q_rope_cpu,
                &keys_f32,
                &values_f32,
                &cells,
                n_heads,
                n_kv,
                head_dim,
                capacity,
                scale_attn,
                &mut scores_buf,
                &mut attended_cpu,
            );
        }
    }
    let gated_cpu: Vec<f32> = attended_cpu
        .iter()
        .zip(&gate_cpu)
        .map(|(a, g)| a * math::sigmoid(*g))
        .collect();
    relatorio("attended", &attended_plano, &attended_cpu);
    relatorio("gated", &gated_plano, &gated_cpu);
    let dif = relatorio("out", &out_plano, &saida_cpu);
    assert_eq!(
        dif, 0.0,
        "saída da camada QSA deve bater bit a bit com o CPU"
    );
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn diagnostica_qsa_plano_camada_real() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let layer = camada_qsa(&model, 3);
    let cpu = CpuBackend::with_threads(4).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    let capacity = 128usize;
    let mut cache_cpu =
        Qwen4Cache::new_with_dtypes(&config, capacity, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache cpu");
    let mut cache_plan =
        Qwen4Cache::new_with_dtypes(&config, capacity, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache plano");
    for (pos, seed) in [(0usize, 900u64), (1, 901)] {
        let input = pseudo(config.n_embd, seed, 1.2);
        diagnostica_posicao(
            layer,
            &cpu,
            &gpu,
            &mut cache_cpu,
            &mut cache_plan,
            &input,
            pos,
        );
        cache_cpu.advance().expect("avançar");
        cache_plan.advance().expect("avançar");
        cache_plan.mark_qsa_layer_on_device(layer.layer());
    }
}

// Executa uma camada QSA no plano como `qsa_layer::run` (cópia de diagnóstico).
#[allow(clippy::too_many_arguments)]
fn camada_qsa_plano(
    model: &Qwen4Model,
    cpu: &dyn Backend,
    gpu: &dyn Backend,
    index: usize,
    cache: &mut Qwen4Cache,
    workspace: &mut Qwen4Workspace,
    pending: &mut Option<(Vec<f32>, Vec<f32>)>,
    next_needs_host: bool,
) -> Vec<f32> {
    use super::super::blocks::AttentionWeights;
    use super::super::device_forward::hc_plan;
    use super::super::hc;
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let block = &model.weights.blocks[index];
    let layer = match &block.attn {
        AttentionWeights::Qsa(layer) => layer,
        AttentionWeights::Delta(_) => panic!("qsa esperada"),
    };
    let n_heads = layer.n_heads;
    let head_dim = layer.head_dim;
    let position = cache.position();
    let capacity = cache.capacity();
    if let Some((block_moe, inject)) = pending.take() {
        hc::combine(&mut workspace.residual, &block_moe, &inject, n_embd).expect("comb");
    }
    let cache_id = cache.device_id();
    let upload_state = !cache.qsa_layer_on_device(index);
    let mut plan = gpu.begin_device_plan().expect("plano").expect("plano");
    let residual = device_forward::alloc(&mut *plan, &[hc_count, n_embd]).expect("alloc");
    device_forward::upload_f32(
        &mut *plan,
        residual,
        &[hc_count, n_embd],
        &workspace.residual,
    )
    .expect("upload residual");
    let mix = hc_plan::mix(&mut *plan, &block.attn_mix, residual).expect("mix");
    let inject = mix.inject.expect("inject");
    let (keys, values, raw, pooled) = {
        let layer_cache = cache.qsa_mut(index).expect("cache qsa");
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (raw_values, pooled_values) = if upload_state {
            (layer_cache.raw_values(), layer_cache.pooled_values())
        } else {
            (Vec::new(), Vec::new())
        };
        plan.attach_qsa_state(
            cache_id,
            index,
            keys_t,
            values_t,
            &raw_values,
            &pooled_values,
            layer_cache.indexer_dim(),
            layer_cache.kpool(),
            if upload_state { position } else { 0 },
            upload_state,
        )
        .expect("attach")
    };
    let prepared = qsa_plan::prepare(
        &mut *plan, layer, mix.mixed, keys, values, raw, pooled, position, capacity,
    )
    .expect("prepare");
    plan.request_readback(prepared.query).expect("rb q");
    plan.request_readback(prepared.gate).expect("rb gate");
    plan.request_readback(inject).expect("rb inject");
    if let Some(scores) = prepared.scores {
        plan.request_readback(scores).expect("rb scores");
    }
    plan.commit().expect("commit");
    let head_values = n_heads * head_dim;
    let mut query_host = vec![0.0f32; head_values];
    device_forward::download_f32(
        &mut *plan,
        prepared.query,
        &[n_heads, head_dim],
        &mut query_host,
    )
    .expect("ler q");
    let mut gate_host = vec![0.0f32; head_values];
    device_forward::download_f32(
        &mut *plan,
        prepared.gate,
        &[n_heads, head_dim],
        &mut gate_host,
    )
    .expect("ler gate");
    let mut inject_host = vec![0.0f32; hc_count];
    device_forward::download_f32(&mut *plan, inject, &[hc_count], &mut inject_host)
        .expect("ler inject");
    let kpool = layer.indexer.kpool();
    let scores_host = match prepared.scores {
        Some(scores) => {
            let blocks = (position + 1) / kpool;
            let mut values = vec![0.0f32; blocks];
            device_forward::download_f32(&mut *plan, scores, &[blocks], &mut values)
                .expect("ler scores");
            values
        }
        None => Vec::new(),
    };
    drop(plan);
    let cells = qsa_plan::select_cells(&scores_host, layer.indexer.top_blocks(), kpool, position);

    let mut plan = gpu.begin_device_plan().expect("plano").expect("plano");
    let residual = device_forward::alloc(&mut *plan, &[hc_count, n_embd]).expect("alloc");
    device_forward::upload_f32(
        &mut *plan,
        residual,
        &[hc_count, n_embd],
        &workspace.residual,
    )
    .expect("upload residual");
    let inject_id = device_forward::alloc(&mut *plan, &[hc_count]).expect("alloc");
    device_forward::upload_f32(&mut *plan, inject_id, &[hc_count], &inject_host).expect("upload");
    let (keys, values) = {
        let layer_cache = cache.qsa_mut(index).expect("cache qsa");
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (keys_id, values_id, _, _) = plan
            .attach_qsa_state(
                cache_id,
                index,
                keys_t,
                values_t,
                &[],
                &[],
                layer_cache.indexer_dim(),
                layer_cache.kpool(),
                0,
                false,
            )
            .expect("reuso");
        (keys_id, values_id)
    };
    let query_id = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
    device_forward::upload_f32(&mut *plan, query_id, &[n_heads, head_dim], &query_host)
        .expect("upload q");
    let gate_id = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
    device_forward::upload_f32(&mut *plan, gate_id, &[n_heads, head_dim], &gate_host)
        .expect("upload gate");
    let cells_id = device_forward::alloc(&mut *plan, &[cells.len()]).expect("alloc");
    let mut cell_bytes = Vec::with_capacity(cells.len() * 4);
    for &cell in &cells {
        cell_bytes.extend_from_slice(&(cell as u32).to_le_bytes());
    }
    plan.upload_region_bytes(cells_id, 0, &cell_bytes)
        .expect("células");
    let attn_out = qsa_plan::attend(
        &mut *plan, layer, query_id, gate_id, keys, values, cells_id, capacity,
    )
    .expect("attend");
    plan.hc_combine(residual, attn_out, inject_id, n_embd)
        .expect("combine");
    let ffn_mix = hc_plan::mix(&mut *plan, &block.ffn_mix, residual).expect("ffn mix");
    let inject_ffn = ffn_mix.inject.expect("inject ffn");
    plan.request_readback(residual).expect("rb residual");
    plan.request_readback(ffn_mix.mixed).expect("rb mixed");
    plan.request_readback(inject_ffn).expect("rb inject ffn");
    plan.commit().expect("commit");
    let mut residual_host = vec![0.0f32; hc_count * n_embd];
    device_forward::download_f32(
        &mut *plan,
        residual,
        &[hc_count, n_embd],
        &mut residual_host,
    )
    .expect("ler residual");
    let mut mixed_host = vec![0.0f32; n_embd];
    device_forward::download_f32(&mut *plan, ffn_mix.mixed, &[n_embd], &mut mixed_host)
        .expect("ler mixed");
    let mut inject_ffn_host = vec![0.0f32; hc_count];
    device_forward::download_f32(&mut *plan, inject_ffn, &[hc_count], &mut inject_ffn_host)
        .expect("ler inject ffn");
    drop(plan);
    cache.mark_qsa_layer_on_device(index);
    workspace.residual.copy_from_slice(&residual_host);
    block
        .ffn
        .forward(
            cpu,
            &mixed_host,
            &mut workspace.block,
            &mut workspace.moe[index],
        )
        .expect("moe");
    if next_needs_host {
        hc::combine(
            &mut workspace.residual,
            &workspace.block,
            &inject_ffn_host,
            n_embd,
        )
        .expect("combine ffn");
    } else {
        *pending = Some((workspace.block.clone(), inject_ffn_host));
    }
    workspace.residual.clone()
}

// Passo completo no plano (cópia de `step_plan` com o combine adiado aplicado
// no host a cada camada, para o residual de cada camada ficar completo).
fn passo_plano_por_camada(
    model: &Qwen4Model,
    cpu: &CpuBackend,
    gpu: &VulkanBackend,
    token: u32,
    cache: &mut Qwen4Cache,
) -> Vec<Vec<f32>> {
    use super::super::blocks::AttentionWeights;
    use super::super::hc;
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let mut ws = model.workspace().expect("ws");
    cpu.embedding(&model.weights.token_embd, token as usize, &mut ws.embedding)
        .expect("embedding");
    let emb = ws.embedding.as_f32().expect("F32").to_vec();
    ws.residual.clear();
    for _ in 0..hc_count {
        ws.residual.extend_from_slice(&emb);
    }
    let mut pending: Option<(Vec<f32>, Vec<f32>)> = None;
    let mut residuais = Vec::with_capacity(config.n_layers);
    for index in 0..config.n_layers {
        if config.is_ple(index) {
            if let Some((block_moe, inject)) = pending.take() {
                hc::combine(&mut ws.residual, &block_moe, &inject, n_embd).expect("comb");
            }
            let ple = model.weights.ple.as_ref().expect("ple");
            ws.residual = ple
                .forward_token(cpu, &ws.residual, token, cache)
                .expect("ple");
        }
        let next_needs_host = index + 1 < config.n_layers
            && (!config.is_recurrent(index + 1) || config.is_ple(index + 1));
        match &model.weights.blocks[index].attn {
            AttentionWeights::Qsa(_) => {
                camada_qsa_plano(
                    model,
                    cpu,
                    gpu,
                    index,
                    cache,
                    &mut ws,
                    &mut pending,
                    next_needs_host,
                );
            }
            AttentionWeights::Delta(_) => {
                super::hibrido_plano::camada_delta_plano(
                    model,
                    cpu,
                    gpu,
                    index,
                    cache,
                    &mut ws,
                    &mut pending,
                    next_needs_host,
                );
            }
        }
        if let Some((block_moe, inject)) = pending.take() {
            hc::combine(&mut ws.residual, &block_moe, &inject, n_embd).expect("comb");
        }
        residuais.push(ws.residual.clone());
    }
    residuais
}

// Passo completo no CPU (cópia de `step`), devolvendo o residual por camada.
fn passo_cpu_por_camada(
    model: &Qwen4Model,
    cpu: &CpuBackend,
    token: u32,
    cache: &mut Qwen4Cache,
) -> Vec<Vec<f32>> {
    use super::super::blocks::AttentionWeights;
    use super::super::hc;
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let mut ws = model.workspace().expect("ws");
    cpu.embedding(&model.weights.token_embd, token as usize, &mut ws.embedding)
        .expect("embedding");
    let emb = ws.embedding.as_f32().expect("F32").to_vec();
    ws.residual.clear();
    for _ in 0..hc_count {
        ws.residual.extend_from_slice(&emb);
    }
    let mut residuais = Vec::with_capacity(config.n_layers);
    for index in 0..config.n_layers {
        if let Some(ple) = &model.weights.ple {
            if ple.layer() == index {
                ws.residual = ple
                    .forward_token(cpu, &ws.residual, token, cache)
                    .expect("ple");
            }
        }
        let block = &model.weights.blocks[index];
        block
            .attn_mix
            .mix(
                cpu,
                &ws.residual,
                &mut ws.mixed,
                Some(&mut ws.inject),
                &mut ws.hc,
            )
            .expect("mix");
        ws.block = match &block.attn {
            AttentionWeights::Qsa(layer) => {
                layer.forward_token(cpu, &ws.mixed, cache).expect("qsa")
            }
            AttentionWeights::Delta(layer) => {
                layer.forward_token(cpu, &ws.mixed, cache).expect("delta")
            }
        };
        hc::combine(&mut ws.residual, &ws.block, &ws.inject, n_embd).expect("comb");
        block
            .ffn_mix
            .mix(
                cpu,
                &ws.residual,
                &mut ws.mixed,
                Some(&mut ws.inject),
                &mut ws.hc,
            )
            .expect("ffn mix");
        block
            .ffn
            .forward(cpu, &ws.mixed, &mut ws.block, &mut ws.moe[index])
            .expect("moe");
        hc::combine(&mut ws.residual, &ws.block, &ws.inject, n_embd).expect("comb");
        residuais.push(ws.residual.clone());
    }
    residuais
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn passo_plano_bate_com_cpu_por_camada_apos_prefill() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let cpu = CpuBackend::with_threads(4).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("preload híbrido");
    let capacity = 128usize;
    let novo_cache = || {
        Qwen4Cache::new_with_dtypes(&config, capacity, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache")
    };
    let mut cache_cpu = novo_cache();
    let mut cache_plan = novo_cache();
    let prompt: Vec<u32> = (0..16)
        .map(|i| ((i * 7 + 1) % config.n_vocab) as u32)
        .collect();
    model
        .forward_tokens(&cpu, &prompt, &mut cache_cpu)
        .expect("prefill cpu");
    model
        .forward_tokens(&cpu, &prompt, &mut cache_plan)
        .expect("prefill plano");
    let mut token = 1u32;
    for passo in 0..2 {
        let cpu_res = passo_cpu_por_camada(&model, &cpu, token, &mut cache_cpu);
        let plan_res = passo_plano_por_camada(&model, &cpu, &gpu, token, &mut cache_plan);
        println!("passo {passo} (posição {}):", cache_cpu.len());
        for (index, (a, b)) in plan_res.iter().zip(&cpu_res).enumerate() {
            let dif = max_abs(a, b);
            let kind = if config.is_recurrent(index) {
                "delta"
            } else {
                "qsa"
            };
            println!(
                "  camada {index:2} ({kind:5}): dif {dif:.3e} | max|ref| {:.3e}",
                max_mag(b)
            );
            assert_eq!(dif, 0.0, "camada {index} divergiu no passo {passo}");
        }
        let last = &cpu_res[cpu_res.len() - 1];
        let n_embd = config.n_embd;
        let logits = model
            .logits(&cpu, &last[last.len() - n_embd..])
            .expect("logits");
        token = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| {
                if v > best.1 { (i, v) } else { best }
            })
            .0 as u32;
        cache_cpu.advance().expect("avançar cpu");
        cache_plan.advance().expect("avançar plano");
    }
}
