//! Testes da camada QSA no plano Vulkan (F3): `prepare` + seleção no host +
//! `attend` contra o caminho CPU `QsaLayer::forward_token`, com cache q4_0 no
//! host e estado persistente no dispositivo, e a volta do estado do
//! dispositivo para o host (continuação no CPU).

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};
use lobster_core_vulkan::{VulkanBackend, VulkanError};

use super::super::Qwen4Cache;
use super::super::config::{Qwen4Config, Qwen4SsmConfig};
use super::super::device_forward::{self, qsa_plan};
use super::super::qsa::{IndexerWeights, QsaLayer};
use super::qsa_ref::pseudo_values;
use crate::KvCacheDtype;

const N_EMBD: usize = 32;
const N_HEADS: usize = 2;
const N_KV: usize = 1;
const HEAD_DIM: usize = 64;
const ROPE_DIM: usize = 16;
const IDX_HEADS: usize = 2;
const IDX_DIM: usize = 32;
const KPOOL: usize = 4;
const TOP_K: usize = 8;
const EPSILON: f32 = 1e-6;
const THETA: f32 = 10_000.0;

// Backend Vulkan ou `None` quando o ambiente não tem Vulkan.
fn vulkan_or_skip() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(backend) => Some(backend),
        Err(VulkanError::Unavailable(reason)) => {
            eprintln!("teste ignorado: Vulkan indisponível ({reason})");
            None
        }
        Err(err) => panic!("falha ao inicializar o backend Vulkan: {err}"),
    }
}

// Configuração pequena com `head_dim` múltiplo de 64 (exigido pelo KV q4_0
// do plano) e indexador de dimensão múltipla de 8.
fn test_config() -> Qwen4Config {
    Qwen4Config {
        n_vocab: 8,
        block_count: 1,
        nextn_predict_layers: 0,
        n_layers: 1,
        n_embd: N_EMBD,
        n_heads: N_HEADS,
        n_kv_heads: N_KV,
        head_dim: HEAD_DIM,
        context_length: 64,
        rms_epsilon: EPSILON,
        rope_theta: THETA,
        rope_dim: ROPE_DIM,
        rope_sections: [4, 2, 2, 0],
        recurrent: vec![false],
        compress_ratios: vec![KPOOL],
        compress_ratio: KPOOL,
        n_expert: 2,
        n_expert_used: 1,
        expert_ff: 4,
        expert_shared_ff: 4,
        ssm: Qwen4SsmConfig {
            conv_kernel: 2,
            state_size: 2,
            group_count: 1,
            time_step_rank: 1,
            inner_size: 2,
        },
        hc_count: 2,
        hc_low_rank: 2,
        indexer_head_count: IDX_HEADS,
        indexer_key_length: IDX_DIM,
        indexer_top_k: TOP_K,
        ple: None,
    }
}

// Matriz F32 row-major `[rows, cols]`.
fn matrix(values: &[f32], rows: usize, cols: usize) -> Tensor {
    assert_eq!(values.len(), rows * cols);
    Tensor::from_f32(Shape::new(vec![rows, cols]), values.to_vec()).expect("tensor F32")
}

// Gama de norma próxima de 1.
fn gamma(seed: u64, count: usize) -> Vec<f32> {
    pseudo_values(seed, count, 0.1)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect()
}

// Camada QSA sintética com as dimensões do teste.
fn build_layer(config: &Qwen4Config) -> QsaLayer {
    QsaLayer::new(
        0,
        config,
        matrix(
            &pseudo_values(601, 2 * HEAD_DIM * N_HEADS * N_EMBD, 0.25),
            2 * HEAD_DIM * N_HEADS,
            N_EMBD,
        ),
        matrix(
            &pseudo_values(602, N_KV * HEAD_DIM * N_EMBD, 0.25),
            N_KV * HEAD_DIM,
            N_EMBD,
        ),
        matrix(
            &pseudo_values(603, N_KV * HEAD_DIM * N_EMBD, 0.25),
            N_KV * HEAD_DIM,
            N_EMBD,
        ),
        gamma(604, HEAD_DIM),
        gamma(605, HEAD_DIM),
        matrix(
            &pseudo_values(606, N_EMBD * N_HEADS * HEAD_DIM, 0.25),
            N_EMBD,
            N_HEADS * HEAD_DIM,
        ),
        IndexerWeights {
            q_proj: matrix(
                &pseudo_values(607, IDX_HEADS * IDX_DIM * N_EMBD, 0.25),
                IDX_HEADS * IDX_DIM,
                N_EMBD,
            ),
            k_proj: matrix(&pseudo_values(608, IDX_DIM * N_EMBD, 0.25), IDX_DIM, N_EMBD),
            q_norm: gamma(609, IDX_DIM),
            k_norm: gamma(610, IDX_DIM),
        },
    )
    .expect("camada QSA de teste válida")
}

// Cache q4_0 zerado do teste (mesma configuração dos dois caminhos).
fn cache_q4_0(config: &Qwen4Config, capacity: usize) -> Qwen4Cache {
    Qwen4Cache::new_with_dtypes(config, capacity, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
        .expect("cache q4_0")
}

// Executa um token da camada QSA no plano, espelhando `qsa_layer::run` sem as
// hyper-connections e a MoE.
fn passo_plano(
    layer: &QsaLayer,
    gpu: &dyn Backend,
    input: &[f32],
    cache: &mut Qwen4Cache,
) -> Vec<f32> {
    let position = cache.len();
    let capacity = cache.capacity();
    let n_embd = layer.n_embd;
    let n_heads = layer.n_heads;
    let head_dim = layer.head_dim;
    let kpool = layer.indexer.kpool();
    let cache_id = cache.device_id();
    let upload_state = !cache.qsa_layer_on_device(0);

    // Primeira submissão: projeções, normas, RoPE, KV q4_0, indexador e
    // pontuação dos blocos.
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let mixed_id = device_forward::alloc(&mut *plan, &[n_embd]).expect("alloc");
    device_forward::upload_f32(&mut *plan, mixed_id, &[n_embd], input).expect("upload");
    let (keys, values, raw, pooled) = {
        let layer_cache = cache.qsa_mut(0).expect("cache qsa");
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (raw_values, pooled_values) = if upload_state {
            (layer_cache.raw_values(), layer_cache.pooled_values())
        } else {
            (Vec::new(), Vec::new())
        };
        plan.attach_qsa_state(
            cache_id,
            0,
            keys_t,
            values_t,
            &raw_values,
            &pooled_values,
            layer_cache.indexer_dim(),
            layer_cache.kpool(),
            if upload_state { position } else { 0 },
            upload_state,
        )
        .expect("attach qsa")
    };
    let prepared = qsa_plan::prepare(
        &mut *plan, layer, mixed_id, keys, values, raw, pooled, position, capacity,
    )
    .expect("prepare");
    plan.request_readback(prepared.query).expect("rb query");
    plan.request_readback(prepared.gate).expect("rb gate");
    if let Some(scores) = prepared.scores {
        plan.request_readback(scores).expect("rb scores");
    }
    plan.commit().expect("commit");
    let head_values = n_heads * head_dim;
    let mut query = vec![0.0f32; head_values];
    device_forward::download_f32(&mut *plan, prepared.query, &[n_heads, head_dim], &mut query)
        .expect("ler query");
    let mut gate = vec![0.0f32; head_values];
    device_forward::download_f32(&mut *plan, prepared.gate, &[n_heads, head_dim], &mut gate)
        .expect("ler gate");
    let scores = match prepared.scores {
        Some(id) => {
            let blocks = (position + 1) / kpool;
            let mut values = vec![0.0f32; blocks];
            device_forward::download_f32(&mut *plan, id, &[blocks], &mut values)
                .expect("ler scores");
            values
        }
        None => Vec::new(),
    };
    drop(plan);
    let cells = qsa_plan::select_cells(&scores, layer.indexer.top_blocks(), kpool, position);

    // Segunda submissão: atenção nas células escolhidas, gate e saída.
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys, values) = {
        let layer_cache = cache.qsa_mut(0).expect("cache qsa");
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (keys_id, values_id, _, _) = plan
            .attach_qsa_state(
                cache_id,
                0,
                keys_t,
                values_t,
                &[],
                &[],
                layer_cache.indexer_dim(),
                layer_cache.kpool(),
                0,
                false,
            )
            .expect("reuso qsa");
        (keys_id, values_id)
    };
    let query_id = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
    device_forward::upload_f32(&mut *plan, query_id, &[n_heads, head_dim], &query).expect("upload");
    let gate_id = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
    device_forward::upload_f32(&mut *plan, gate_id, &[n_heads, head_dim], &gate).expect("upload");
    let cells_id = device_forward::alloc(&mut *plan, &[cells.len()]).expect("alloc");
    let mut cell_bytes = Vec::with_capacity(cells.len() * 4);
    for &cell in &cells {
        cell_bytes.extend_from_slice(&(cell as u32).to_le_bytes());
    }
    plan.upload_region_bytes(cells_id, 0, &cell_bytes)
        .expect("células");
    let out_id = qsa_plan::attend(
        &mut *plan, layer, query_id, gate_id, keys, values, cells_id, capacity,
    )
    .expect("attend");
    plan.request_readback(out_id).expect("rb out");
    plan.commit().expect("commit");
    let mut out = vec![0.0f32; n_embd];
    device_forward::download_f32(&mut *plan, out_id, &[n_embd], &mut out).expect("ler out");
    drop(plan);
    cache.mark_qsa_layer_on_device(0);
    out
}

// Traz o estado QSA da camada 0 do dispositivo para o cache do host, como
// `pull_device_state` faz (aqui só há a camada QSA).
fn pull_qsa(gpu: &VulkanBackend, cache: &mut Qwen4Cache) {
    let cache_id = cache.device_id();
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let (keys_id, values_id, raw_id, pooled_id, n_kv, capacity, head_dim, dim, blocks) = {
        let layer_cache = cache.qsa_mut(0).expect("cache qsa");
        let (keys_t, values_t) = layer_cache.kv_tensors();
        let (keys_id, values_id, raw_id, pooled_id) = plan
            .attach_qsa_state(
                cache_id,
                0,
                keys_t,
                values_t,
                &[],
                &[],
                layer_cache.indexer_dim(),
                layer_cache.kpool(),
                0,
                false,
            )
            .expect("attach para leitura");
        (
            keys_id,
            values_id,
            raw_id,
            pooled_id,
            layer_cache.n_kv_heads(),
            layer_cache.capacity(),
            layer_cache.head_dim(),
            layer_cache.indexer_dim(),
            layer_cache.max_blocks(),
        )
    };
    for id in [keys_id, values_id, raw_id, pooled_id] {
        plan.request_readback(id).expect("rb");
    }
    plan.commit().expect("commit");
    let shape = Shape::new(vec![n_kv, capacity, head_dim]);
    let kv_bytes = n_kv * capacity * (head_dim / 32) * 18;
    let mut keys =
        Tensor::from_quantized(DType::Q4_0, shape.clone(), vec![0u8; kv_bytes]).expect("keys");
    let mut values =
        Tensor::from_quantized(DType::Q4_0, shape, vec![0u8; kv_bytes]).expect("values");
    plan.read_output(keys_id, &mut keys).expect("ler keys");
    plan.read_output(values_id, &mut values)
        .expect("ler values");
    let mut raw = Tensor::zeros_f32(Shape::new(vec![capacity, dim])).expect("raw");
    let mut pooled = Tensor::zeros_f32(Shape::new(vec![blocks, dim])).expect("pooled");
    plan.read_output(raw_id, &mut raw).expect("ler raw");
    plan.read_output(pooled_id, &mut pooled)
        .expect("ler pooled");
    drop(plan);
    let raw_values = raw.as_f32().expect("F32").to_vec();
    let pooled_values = pooled.as_f32().expect("F32").to_vec();
    let layer_cache = cache.qsa_mut(0).expect("cache qsa");
    {
        let (keys_dst, values_dst) = layer_cache.kv_tensors_mut();
        keys_dst
            .as_bytes_mut()
            .expect("q4_0")
            .copy_from_slice(keys.as_bytes().expect("q4_0"));
        values_dst
            .as_bytes_mut()
            .expect("q4_0")
            .copy_from_slice(values.as_bytes().expect("q4_0"));
    }
    layer_cache
        .restore_index(&raw_values, &pooled_values)
        .expect("restaurar indexador");
    cache.mark_qsa_host_valid();
}

// Compara dois vetores com tolerância relativa apertada (os pesos densos F32
// do teste sintético usam reduções diferentes no CPU e no plano; os pesos
// reais Q8_0/F16 são cobertos pelos diagnósticos opt-in e pela sonda).
fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: tamanho");
    let mut max_diff = 0.0f32;
    let mut worst = 0usize;
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        if diff > max_diff {
            max_diff = diff;
            worst = index;
        }
        let tolerance = 1e-6 * (1.0 + e.abs());
        assert!(
            diff <= tolerance,
            "{label}[{index}]: {a} vs {e} (diferença {diff}, tolerância {tolerance}; pior {worst} com {max_diff})"
        );
    }
}

#[test]
fn plano_qsa_bate_com_cpu_em_cache_q4_0() {
    let config = test_config();
    let layer = build_layer(&config);
    let cpu = CpuBackend::with_threads(1).expect("cpu");
    let Some(gpu) = vulkan_or_skip() else {
        return;
    };
    let capacity = 16usize;
    let mut cache_plan = cache_q4_0(&config, capacity);
    let mut cache_cpu = cache_q4_0(&config, capacity);
    assert!(cache_plan.qsa_mut(0).expect("qsa").supports_device_q4_0());
    // 14 tokens: kpool=4 e top_blocks=2, então a partir da posição 11 há mais
    // blocos completos do que o topo e a seleção descarta blocos.
    let inputs: Vec<Vec<f32>> = (0..14)
        .map(|t| pseudo_values(700 + t as u64, N_EMBD, 0.6))
        .collect();
    for (t, input) in inputs.iter().enumerate() {
        let expected = layer
            .forward_token(&cpu, input, &mut cache_cpu)
            .expect("forward cpu");
        let actual = passo_plano(&layer, &gpu, input, &mut cache_plan);
        assert_close(&actual, &expected, &format!("token {t}"));
        cache_cpu.advance().expect("avançar cpu");
        cache_plan.advance().expect("avançar plano");
    }
    assert_eq!(cache_plan.len(), inputs.len());
    assert_eq!(cache_cpu.len(), inputs.len());
    assert!(cache_plan.qsa_layer_on_device(0));
}

#[test]
fn estado_qsa_puxado_do_dispositivo_continua_no_cpu() {
    let config = test_config();
    let layer = build_layer(&config);
    let cpu = CpuBackend::with_threads(1).expect("cpu");
    let Some(gpu) = vulkan_or_skip() else {
        return;
    };
    let capacity = 16usize;
    let mut cache_plan = cache_q4_0(&config, capacity);
    let mut cache_cpu = cache_q4_0(&config, capacity);
    let inputs: Vec<Vec<f32>> = (0..8)
        .map(|t| pseudo_values(800 + t as u64, N_EMBD, 0.6))
        .collect();
    for (t, input) in inputs[..5].iter().enumerate() {
        let expected = layer
            .forward_token(&cpu, input, &mut cache_cpu)
            .expect("forward cpu");
        let actual = passo_plano(&layer, &gpu, input, &mut cache_plan);
        assert_close(&actual, &expected, &format!("plano token {t}"));
        cache_cpu.advance().expect("avançar cpu");
        cache_plan.advance().expect("avançar plano");
    }
    pull_qsa(&gpu, &mut cache_plan);
    assert!(cache_plan.device_state_host_valid());
    assert!(!cache_plan.qsa_layer_on_device(0));
    // Os próximos tokens seguem no CPU a partir do estado puxado.
    for (t, input) in inputs[5..].iter().enumerate() {
        let expected = layer
            .forward_token(&cpu, input, &mut cache_cpu)
            .expect("forward cpu");
        let actual = layer
            .forward_token(&cpu, input, &mut cache_plan)
            .expect("forward cpu após pull");
        assert_close(&actual, &expected, &format!("pós-pull token {t}"));
        cache_cpu.advance().expect("avançar cpu");
        cache_plan.advance().expect("avançar plano");
    }
}
