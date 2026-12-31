//! Diagnóstico opt-in das operações da delta net no plano Vulkan (F2) contra
//! a referência escalar/CPU, com os pesos reais da camada 0 do Qwen4.
//!
//! Executa a cadeia inteira da camada no plano (`qkv`/`z`, `beta`/`alpha`,
//! portões, conv, L2 norm, recorrência, norma com gate e `ssm_out`), lê cada
//! estágio e aponta onde a diferença aparece. Requer `LOBSTER_QWEN4_SHARD1`;
//! execute com `LOBSTER_QWEN4_SHARD1=<shard1> cargo test -p lobster-llm-models --release --lib hibrido_plano -- --ignored --nocapture`.

use std::path::PathBuf;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufSet;

use super::super::blocks::AttentionWeights;
use super::super::delta_net::{BetaAlphaWeights, QkvzWeights};
use super::super::hc;
use super::super::{Qwen4Cache, Qwen4Model};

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

// Compara plano x referência e imprime a linha de diagnóstico.
fn relatorio(nome: &str, plano: &[f32], referencia: &[f32]) {
    let dif = max_abs(plano, referencia);
    let mag = max_mag(referencia);
    let rel = if mag > 0.0 { dif / mag } else { dif };
    println!("  {nome:<14} dif {dif:.3e} | max|ref| {mag:.3e} | rel {rel:.3e}");
}

fn sigmoid(x: f32) -> f32 {
    super::super::math::sigmoid(x)
}

fn silu(x: f32) -> f32 {
    super::super::math::silu(x)
}

fn softplus(x: f32) -> f32 {
    super::super::math::softplus(x)
}

// Produto matriz-vetor no CPU, como `delta_net::linear`.
fn linear_cpu(backend: &dyn Backend, weight: &Tensor, input: &Tensor, rows: usize) -> Vec<f32> {
    let mut out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    backend
        .mat_vec(weight, input, &mut out)
        .expect("mat_vec cpu");
    out.as_f32().expect("F32").to_vec()
}

// Aloca um tensor F32 no plano e envia os valores.
fn enviar(
    plan: &mut dyn lobster_core_backend::DevicePlan,
    dims: &[usize],
    data: &[f32],
) -> lobster_core_backend::DeviceTensorId {
    let id = plan
        .alloc(Shape::new(dims.to_vec()), DType::F32)
        .expect("alloc");
    let host = Tensor::from_f32(Shape::new(dims.to_vec()), data.to_vec()).expect("host");
    plan.upload(id, &host).expect("upload");
    id
}

// Aloca um tensor F32 vazio no plano.
fn alocar(
    plan: &mut dyn lobster_core_backend::DevicePlan,
    dims: &[usize],
) -> lobster_core_backend::DeviceTensorId {
    plan.alloc(Shape::new(dims.to_vec()), DType::F32)
        .expect("alloc")
}

// Lê um tensor F32 do plano após o commit.
fn ler(
    plan: &mut dyn lobster_core_backend::DevicePlan,
    id: lobster_core_backend::DeviceTensorId,
    len: usize,
) -> Vec<f32> {
    let mut out = Tensor::zeros_f32(Shape::new(vec![len])).expect("saída");
    plan.read_output(id, &mut out).expect("ler");
    out.as_f32().expect("F32").to_vec()
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn diagnostica_delta_plano_por_etapa() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let cpu = CpuBackend::with_threads(4).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("preload híbrido");

    let prompt: Vec<u32> = (0..16)
        .map(|i| ((i * 7 + 1) % config.n_vocab) as u32)
        .collect();
    let mut cache_cpu = Qwen4Cache::new(&config, 128).expect("cache cpu");
    let mut cache_plan = Qwen4Cache::new(&config, 128).expect("cache plano");
    let out_c = model
        .forward_tokens(&cpu, &prompt, &mut cache_cpu)
        .expect("prefill cpu");
    let out_p = model
        .forward_tokens(&cpu, &prompt, &mut cache_plan)
        .expect("prefill plano");
    assert_eq!(out_c, out_p, "prefill CPU dos dois caches deve coincidir");
    let last = &out_c[out_c.len() - n_embd..];
    let logits = model.logits(&cpu, last).expect("logits");
    let token = logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 { (i, v) } else { best }
        })
        .0 as u32;

    // Entrada da camada 0: embedding repetido nas correntes + mix de atenção.
    let mut ws = model.workspace().expect("workspace");
    cpu.embedding(&model.weights.token_embd, token as usize, &mut ws.embedding)
        .expect("embedding");
    let emb = ws.embedding.as_f32().expect("F32").to_vec();
    let mut residual = Vec::with_capacity(hc_count * n_embd);
    for _ in 0..hc_count {
        residual.extend_from_slice(&emb);
    }
    let block = &model.weights.blocks[0];
    block
        .attn_mix
        .mix(
            &cpu,
            &residual,
            &mut ws.mixed,
            Some(&mut ws.inject),
            &mut ws.hc,
        )
        .expect("mix");
    let mixed = ws.mixed.clone();
    let layer = match &block.attn {
        AttentionWeights::Delta(layer) => layer,
        AttentionWeights::Qsa(_) => panic!("camada 0 deveria ser delta net"),
    };
    let out_cpu = layer
        .forward_token(&cpu, &mixed, &mut cache_cpu)
        .expect("delta cpu");

    // Referência escalar/CPU de cada estágio, a partir do estado do cache.
    let (history0, state0) = {
        let delta = cache_plan.delta_mut(0).expect("delta cache");
        (delta.history().to_vec(), delta.state().to_vec())
    };
    let input_t = Tensor::from_f32(Shape::new(vec![n_embd]), mixed.clone()).expect("entrada");
    let (qkv, z) = match &layer.qkvz {
        QkvzWeights::Merged(w) => {
            let all = linear_cpu(&cpu, w, &input_t, layer.channels + layer.value_dim);
            (
                all[..layer.channels].to_vec(),
                all[layer.channels..].to_vec(),
            )
        }
        QkvzWeights::Separate { qkv, gate } => (
            linear_cpu(&cpu, qkv, &input_t, layer.channels),
            linear_cpu(&cpu, gate, &input_t, layer.value_dim),
        ),
    };
    let (beta_raw, alpha_raw) = match &layer.beta_alpha {
        BetaAlphaWeights::Merged(w) => {
            let all = linear_cpu(&cpu, w, &input_t, 2 * layer.n_v_heads);
            (
                all[..layer.n_v_heads].to_vec(),
                all[layer.n_v_heads..].to_vec(),
            )
        }
        BetaAlphaWeights::Separate { beta, alpha } => (
            linear_cpu(&cpu, beta, &input_t, layer.n_v_heads),
            linear_cpu(&cpu, alpha, &input_t, layer.n_v_heads),
        ),
    };
    let mut history_ref = history0.clone();
    let mut conv_ref = vec![0.0f32; layer.channels];
    for c in 0..layer.channels {
        let row = &layer.conv1d[c * layer.conv_kernel..(c + 1) * layer.conv_kernel];
        let mut sum = 0.0f32;
        for j in 0..layer.conv_kernel - 1 {
            sum += history_ref[j * layer.channels + c] * row[j];
        }
        sum += qkv[c] * row[layer.conv_kernel - 1];
        conv_ref[c] = silu(sum);
    }
    let rows = layer.conv_kernel - 1;
    if rows > 1 {
        history_ref.copy_within(layer.channels..rows * layer.channels, 0);
    }
    history_ref[(rows - 1) * layer.channels..].copy_from_slice(&qkv);
    let mut q_ref = conv_ref[..layer.key_dim].to_vec();
    let mut k_ref = conv_ref[layer.key_dim..2 * layer.key_dim].to_vec();
    let v_ref = conv_ref[2 * layer.key_dim..].to_vec();
    for vetor in [&mut q_ref, &mut k_ref] {
        for head in vetor.chunks_exact_mut(layer.head_dim) {
            let sum: f32 = head.iter().map(|x| x * x).sum();
            let scale = (sum + layer.rms_epsilon).sqrt().recip();
            for x in head.iter_mut() {
                *x *= scale;
            }
        }
    }
    let mut beta_ref = vec![0.0f32; layer.n_v_heads];
    let mut gate_ref = vec![0.0f32; layer.n_v_heads];
    for h in 0..layer.n_v_heads {
        beta_ref[h] = sigmoid(beta_raw[h]);
        gate_ref[h] = softplus(alpha_raw[h] + layer.dt[h]) * layer.ssm_a[h];
    }
    let mut state_ref = state0.clone();
    let mut rec_ref = vec![0.0f32; layer.value_dim];
    let matrix = layer.head_dim * layer.head_dim;
    let scale = 1.0 / (layer.head_dim as f32).sqrt();
    for head in 0..layer.n_v_heads {
        let source = (head % layer.n_k_heads) * layer.head_dim;
        let decay = gate_ref[head].exp();
        let cell = &mut state_ref[head * matrix..(head + 1) * matrix];
        for value in cell.iter_mut() {
            *value *= decay;
        }
        for j in 0..layer.head_dim {
            let row = &mut cell[j * layer.head_dim..(j + 1) * layer.head_dim];
            let projection: f32 = row
                .iter()
                .zip(&k_ref[source..source + layer.head_dim])
                .map(|(a, b)| a * b)
                .sum();
            let delta = (v_ref[head * layer.head_dim + j] - projection) * beta_ref[head];
            for (value, &ki) in row.iter_mut().zip(&k_ref[source..source + layer.head_dim]) {
                *value += delta * ki;
            }
            let read: f32 = row
                .iter()
                .zip(&q_ref[source..source + layer.head_dim])
                .map(|(a, b)| a * b)
                .sum();
            rec_ref[head * layer.head_dim + j] = read * scale;
        }
    }
    let mut gated_ref = vec![0.0f32; layer.value_dim];
    for h in 0..layer.n_v_heads {
        let base = h * layer.head_dim;
        let mean: f32 = rec_ref[base..base + layer.head_dim]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            / layer.head_dim as f32;
        let s = (mean + layer.rms_epsilon).sqrt().recip();
        for i in 0..layer.head_dim {
            gated_ref[base + i] = rec_ref[base + i] * s * layer.norm[i] * sigmoid(z[base + i]);
        }
    }
    let gated_t =
        Tensor::from_f32(Shape::new(vec![layer.value_dim]), gated_ref.clone()).expect("gated");
    let out_ref = linear_cpu(&cpu, &layer.output, &gated_t, n_embd);

    // Cadeia completa no plano, com leitura de cada estágio.
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let mixed_id = enviar(&mut *plan, &[n_embd], &mixed);
    let all = alocar(&mut *plan, &[layer.channels + layer.value_dim]);
    match &layer.qkvz {
        QkvzWeights::Merged(w) => plan.mat_vec(w, mixed_id, all).expect("qkvz"),
        _ => panic!("esperado qkvz combinado"),
    }
    let qkv_id = alocar(&mut *plan, &[layer.channels]);
    plan.copy_region(all, 0, qkv_id, 0, layer.channels * 4)
        .expect("copia qkv");
    let z_id = alocar(&mut *plan, &[layer.value_dim]);
    plan.copy_region(all, layer.channels * 4, z_id, 0, layer.value_dim * 4)
        .expect("copia z");
    let raw_id = alocar(&mut *plan, &[2 * layer.n_v_heads]);
    match &layer.beta_alpha {
        BetaAlphaWeights::Merged(w) => plan.mat_vec(w, mixed_id, raw_id).expect("beta_alpha"),
        _ => panic!("esperado beta/alpha combinado"),
    }
    let beta_id = alocar(&mut *plan, &[layer.n_v_heads]);
    let gate_id = alocar(&mut *plan, &[layer.n_v_heads]);
    plan.delta_gates(
        raw_id,
        layer.dt_tensor(),
        layer.ssm_a_tensor(),
        beta_id,
        gate_id,
    )
    .expect("gates");
    let cache_id = cache_plan.device_id();
    let (history_id, state_id) = {
        let delta = cache_plan.delta_mut(0).expect("delta cache");
        plan.attach_delta_state(cache_id, 0, delta.history(), delta.state(), true)
            .expect("attach")
    };
    let conv_id = alocar(&mut *plan, &[layer.channels]);
    plan.delta_conv_silu(
        qkv_id,
        layer.conv_weight(),
        history_id,
        layer.channels,
        layer.conv_kernel,
        conv_id,
    )
    .expect("conv");
    let q_id = alocar(&mut *plan, &[layer.key_dim]);
    plan.copy_region(conv_id, 0, q_id, 0, layer.key_dim * 4)
        .expect("copia q");
    let k_id = alocar(&mut *plan, &[layer.key_dim]);
    plan.copy_region(conv_id, layer.key_dim * 4, k_id, 0, layer.key_dim * 4)
        .expect("copia k");
    let v_id = alocar(&mut *plan, &[layer.value_dim]);
    plan.copy_region(conv_id, 2 * layer.key_dim * 4, v_id, 0, layer.value_dim * 4)
        .expect("copia v");
    plan.l2_norm_heads(q_id, layer.n_k_heads, layer.head_dim, layer.rms_epsilon)
        .expect("l2 q");
    plan.l2_norm_heads(k_id, layer.n_k_heads, layer.head_dim, layer.rms_epsilon)
        .expect("l2 k");
    let rec_id = alocar(&mut *plan, &[layer.value_dim]);
    plan.delta_recurrence(
        state_id,
        q_id,
        k_id,
        v_id,
        gate_id,
        beta_id,
        layer.n_k_heads,
        layer.head_dim,
        rec_id,
    )
    .expect("recurrence");
    let gated_id = alocar(&mut *plan, &[layer.value_dim]);
    plan.gated_norm_heads(
        rec_id,
        z_id,
        layer.norm_tensor(),
        layer.head_dim,
        layer.rms_epsilon,
        gated_id,
    )
    .expect("gated");
    let out_id = alocar(&mut *plan, &[n_embd]);
    plan.mat_vec(&layer.output, gated_id, out_id)
        .expect("ssm_out");
    for id in [
        all, qkv_id, z_id, raw_id, beta_id, gate_id, history_id, state_id, conv_id, q_id, k_id,
        v_id, rec_id, gated_id, out_id,
    ] {
        plan.request_readback(id).expect("readback");
    }
    plan.commit().expect("commit");

    println!("camada 0, token {token}");
    let all_v = ler(&mut *plan, all, layer.channels + layer.value_dim);
    relatorio("qkv", &all_v[..layer.channels], &qkv);
    relatorio("z", &all_v[layer.channels..], &z);
    relatorio(
        "beta_raw",
        &ler(&mut *plan, raw_id, 2 * layer.n_v_heads)[..layer.n_v_heads],
        &beta_raw,
    );
    relatorio(
        "beta",
        &ler(&mut *plan, beta_id, layer.n_v_heads),
        &beta_ref,
    );
    relatorio(
        "gate",
        &ler(&mut *plan, gate_id, layer.n_v_heads),
        &gate_ref,
    );
    relatorio(
        "history",
        &ler(&mut *plan, history_id, rows * layer.channels),
        &history_ref,
    );
    relatorio("conv", &ler(&mut *plan, conv_id, layer.channels), &conv_ref);
    relatorio("q", &ler(&mut *plan, q_id, layer.key_dim), &q_ref);
    relatorio("k", &ler(&mut *plan, k_id, layer.key_dim), &k_ref);
    relatorio("rec", &ler(&mut *plan, rec_id, layer.value_dim), &rec_ref);
    relatorio(
        "state",
        &ler(&mut *plan, state_id, state_ref.len()),
        &state_ref,
    );
    relatorio(
        "gated",
        &ler(&mut *plan, gated_id, layer.value_dim),
        &gated_ref,
    );
    relatorio("out (ref)", &ler(&mut *plan, out_id, n_embd), &out_ref);
    relatorio("out (cpu)", &ler(&mut *plan, out_id, n_embd), &out_cpu);
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn diagnostica_hc_plano_por_etapa() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let hc = config.hc_count;
    let cpu = CpuBackend::with_threads(4).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("preload híbrido");

    let prompt: Vec<u32> = (0..1)
        .map(|i| ((i * 7 + 1) % config.n_vocab) as u32)
        .collect();
    let mut cache = Qwen4Cache::new(&config, 128).expect("cache");
    let out = model
        .forward_tokens(&cpu, &prompt, &mut cache)
        .expect("prefill");
    let last = &out[out.len() - n_embd..];
    let logits = model.logits(&cpu, last).expect("logits");
    let token = logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 { (i, v) } else { best }
        })
        .0 as u32;
    let mut ws = model.workspace().expect("workspace");
    cpu.embedding(&model.weights.token_embd, token as usize, &mut ws.embedding)
        .expect("embedding");
    let emb = ws.embedding.as_f32().expect("F32").to_vec();
    let mut residual = Vec::with_capacity(hc * n_embd);
    for _ in 0..hc {
        residual.extend_from_slice(&emb);
    }
    let block = &model.weights.blocks[0];
    let mut mixed_cpu = vec![0.0f32; n_embd];
    let mut inject_cpu = vec![0.0f32; hc];
    block
        .attn_mix
        .mix(
            &cpu,
            &residual,
            &mut mixed_cpu,
            Some(&mut inject_cpu),
            &mut ws.hc,
        )
        .expect("mix cpu");
    let mut residual_after = residual.clone();
    hc::combine(
        &mut residual_after,
        &vec![0.5f32; n_embd],
        &inject_cpu,
        n_embd,
    )
    .expect("combine cpu");
    let mut mixed_ffn_cpu = vec![0.0f32; n_embd];
    let mut inject_ffn_cpu = vec![0.0f32; hc];
    block
        .ffn_mix
        .mix(
            &cpu,
            &residual_after,
            &mut mixed_ffn_cpu,
            Some(&mut inject_ffn_cpu),
            &mut ws.hc,
        )
        .expect("mix ffn cpu");

    // Plano: mesma sequência de `hc_plan::mix` e `hc_combine`.
    let mut plan = gpu.begin_device_plan().expect("plano").expect("plano");
    let residual_id = enviar(&mut *plan, &[hc, n_embd], &residual);
    let mix_plan = |plan: &mut dyn lobster_core_backend::DevicePlan,
                    mixer: &super::super::hc::HcMixer,
                    residual_id: lobster_core_backend::DeviceTensorId,
                    ler_extra: bool| {
        use super::super::hc::HcInjectRef;
        let inv_hc = 1.0 / hc as f32;
        let xn = alocar(plan, &[hc, n_embd]);
        plan.rms_norm_grouped(
            residual_id,
            mixer.norm_tensor(),
            n_embd,
            mixer.epsilon(),
            xn,
        )
        .expect("norm");
        plan.reshape(xn, Shape::new(vec![hc * n_embd]))
            .expect("reshape");
        let (lo_in, inject) = match mixer.inject_ref() {
            HcInjectRef::Combined => {
                let down = alocar(plan, &[mixer.low_rank() + hc]);
                plan.mat_vec(mixer.down_weight(), xn, down).expect("down");
                let lo_in = alocar(plan, &[mixer.low_rank()]);
                plan.copy_region(down, 0, lo_in, 0, mixer.low_rank() * 4)
                    .expect("copia lo");
                let inject_raw = alocar(plan, &[hc]);
                plan.copy_region(down, mixer.low_rank() * 4, inject_raw, 0, hc * 4)
                    .expect("copia inject");
                let inject = alocar(plan, &[hc]);
                plan.scale(inject_raw, inv_hc, inject).expect("scale");
                (lo_in, Some(inject))
            }
            HcInjectRef::Separate(w) => {
                let lo_in = alocar(plan, &[mixer.low_rank()]);
                plan.mat_vec(mixer.down_weight(), xn, lo_in).expect("down");
                let inject_raw = alocar(plan, &[hc]);
                plan.mat_vec(w, xn, inject_raw).expect("inject");
                let inject = alocar(plan, &[hc]);
                plan.scale(inject_raw, inv_hc, inject).expect("scale");
                (lo_in, Some(inject))
            }
            HcInjectRef::Absent => {
                let lo_in = alocar(plan, &[mixer.low_rank()]);
                plan.mat_vec(mixer.down_weight(), xn, lo_in).expect("down");
                (lo_in, None)
            }
        };
        let lo = alocar(plan, &[mixer.low_rank()]);
        plan.silu_scaled(lo_in, inv_hc, lo).expect("silu");
        let gate = alocar(plan, &[hc * n_embd]);
        plan.mat_vec(mixer.up_weight(), lo, gate).expect("up");
        let mixed = alocar(plan, &[n_embd]);
        plan.hc_sigmoid_mix(xn, gate, hc, n_embd, inv_hc, mixed)
            .expect("mix");
        if ler_extra {
            plan.request_readback(xn).expect("rb xn");
            plan.request_readback(gate).expect("rb gate");
        }
        plan.request_readback(mixed).expect("rb mixed");
        if let Some(id) = inject {
            plan.request_readback(id).expect("rb inject");
        }
        (mixed, inject, xn, gate)
    };
    let (mixed_id, inject_id, xn_id, gate_id) =
        mix_plan(&mut *plan, &block.attn_mix, residual_id, true);
    let block_id = enviar(&mut *plan, &[n_embd], &vec![0.5f32; n_embd]);
    plan.hc_combine(residual_id, block_id, inject_id.expect("inject"), n_embd)
        .expect("combine plano");
    let (mixed_ffn_id, inject_ffn_id, _, _) =
        mix_plan(&mut *plan, &block.ffn_mix, residual_id, false);
    plan.request_readback(residual_id).expect("rb residual");
    plan.commit().expect("commit");

    let mix_v = ler(&mut *plan, mixed_id, n_embd);
    let inject_v = ler(&mut *plan, inject_id.unwrap(), hc);
    relatorio("mixed", &mix_v, &mixed_cpu);
    relatorio("inject", &inject_v, &inject_cpu);
    let residual_v = ler(&mut *plan, residual_id, hc * n_embd);
    relatorio("residual", &residual_v, &residual_after);
    let mixed_ffn_v = ler(&mut *plan, mixed_ffn_id, n_embd);
    relatorio("mixed_ffn", &mixed_ffn_v, &mixed_ffn_cpu);
    let inject_ffn_v = ler(&mut *plan, inject_ffn_id.unwrap(), hc);
    relatorio("inject_ffn", &inject_ffn_v, &inject_ffn_cpu);
    let xn_v = ler(&mut *plan, xn_id, hc * n_embd);
    let mut xn_cpu = vec![0.0f32; hc * n_embd];
    let norm = block.attn_mix.norm_tensor().as_f32().expect("norm F32");
    super::super::math::grouped_rms_norm(
        &residual,
        norm,
        n_embd,
        block.attn_mix.epsilon(),
        &mut xn_cpu,
    );
    relatorio("xn", &xn_v, &xn_cpu);
    let _ = gate_id;
}

// Estágios de uma camada: (mixed attn, attn out, snap, mixed ffn, moe out).
type EstagiosCamada = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

// Saída de `camada_delta_plano`: mix/attn/snap/mix da FFN, saída MoE e residual.
pub(super) type SaidaCamada = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

// Replica `run_delta_layer` do `device_forward` e devolve o residual final.
#[allow(clippy::too_many_arguments)]
pub(super) fn camada_delta_plano(
    model: &Qwen4Model,
    cpu: &dyn Backend,
    gpu: &dyn Backend,
    index: usize,
    cache: &mut Qwen4Cache,
    workspace: &mut super::super::Qwen4Workspace,
    pending: &mut Option<(Vec<f32>, Vec<f32>)>,
    next_needs_host: bool,
) -> SaidaCamada {
    use super::super::device_forward::{alloc, delta_plan, hc_plan, upload_f32};
    let config = model.config();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let layer = match &model.weights.blocks[index].attn {
        AttentionWeights::Delta(layer) => layer,
        AttentionWeights::Qsa(_) => panic!("delta esperada"),
    };
    let mut plan = gpu.begin_device_plan().expect("plano").expect("plano");
    let residual = alloc(&mut *plan, &[hc_count, n_embd]).expect("alloc");
    upload_f32(
        &mut *plan,
        residual,
        &[hc_count, n_embd],
        &workspace.residual,
    )
    .expect("upload");
    if let Some((block_moe, inject)) = pending.take() {
        let block_id = alloc(&mut *plan, &[n_embd]).expect("alloc");
        upload_f32(&mut *plan, block_id, &[n_embd], &block_moe).expect("upload");
        let inject_id = alloc(&mut *plan, &[hc_count]).expect("alloc");
        upload_f32(&mut *plan, inject_id, &[hc_count], &inject).expect("upload");
        plan.hc_combine(residual, block_id, inject_id, n_embd)
            .expect("combine");
    }
    let block = &model.weights.blocks[index];
    let mix = hc_plan::mix(&mut *plan, &block.attn_mix, residual).expect("mix");
    let inject = mix.inject.expect("inject");
    let upload_state = !cache.delta_layer_on_device(index);
    let cache_id = cache.device_id();
    let (history, state) = {
        let delta = cache.delta_mut(index).expect("delta cache");
        plan.attach_delta_state(
            cache_id,
            index,
            delta.history(),
            delta.state(),
            upload_state,
        )
        .expect("attach")
    };
    let attn_out =
        delta_plan::attention(&mut *plan, layer, mix.mixed, history, state).expect("attention");
    plan.hc_combine(residual, attn_out, inject, n_embd)
        .expect("combine");
    let snap = alloc(&mut *plan, &[hc_count, n_embd]).expect("snap");
    plan.copy_region(residual, 0, snap, 0, hc_count * n_embd * 4)
        .expect("snap copy");
    let ffn_mix = hc_plan::mix(&mut *plan, &block.ffn_mix, residual).expect("ffn mix");
    let inject_ffn = ffn_mix.inject.expect("inject ffn");
    plan.request_readback(mix.mixed).expect("rb mix");
    plan.request_readback(attn_out).expect("rb attn");
    plan.request_readback(snap).expect("rb snap");
    plan.request_readback(residual).expect("rb");
    plan.request_readback(ffn_mix.mixed).expect("rb");
    plan.request_readback(inject_ffn).expect("rb");
    plan.commit().expect("commit");
    let mut residual_host = vec![0.0f32; hc_count * n_embd];
    let mut mixed_host = vec![0.0f32; n_embd];
    let mut inject_host = vec![0.0f32; hc_count];
    let mut attn_mix_host = vec![0.0f32; n_embd];
    let mut attn_out_host = vec![0.0f32; n_embd];
    let mut snap_host = vec![0.0f32; hc_count * n_embd];
    {
        let mut buf = Tensor::zeros_f32(Shape::new(vec![hc_count, n_embd])).expect("buf");
        plan.read_output(residual, &mut buf).expect("ler residual");
        residual_host.copy_from_slice(buf.as_f32().expect("F32"));
        let mut buf = Tensor::zeros_f32(Shape::new(vec![n_embd])).expect("buf");
        plan.read_output(ffn_mix.mixed, &mut buf)
            .expect("ler mixed");
        mixed_host.copy_from_slice(buf.as_f32().expect("F32"));
        let mut buf = Tensor::zeros_f32(Shape::new(vec![hc_count])).expect("buf");
        plan.read_output(inject_ffn, &mut buf).expect("ler inject");
        inject_host.copy_from_slice(buf.as_f32().expect("F32"));
        let mut buf = Tensor::zeros_f32(Shape::new(vec![n_embd])).expect("buf");
        plan.read_output(mix.mixed, &mut buf)
            .expect("ler attn mixed");
        attn_mix_host.copy_from_slice(buf.as_f32().expect("F32"));
        let mut buf = Tensor::zeros_f32(Shape::new(vec![n_embd])).expect("buf");
        plan.read_output(attn_out, &mut buf).expect("ler attn out");
        attn_out_host.copy_from_slice(buf.as_f32().expect("F32"));
        let mut buf = Tensor::zeros_f32(Shape::new(vec![hc_count, n_embd])).expect("buf");
        plan.read_output(snap, &mut buf).expect("ler snap");
        snap_host.copy_from_slice(buf.as_f32().expect("F32"));
    }
    drop(plan);
    cache.mark_delta_layer_on_device(index);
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
            &inject_host,
            n_embd,
        )
        .expect("combine");
    } else {
        *pending = Some((workspace.block.clone(), inject_host));
    }
    (
        attn_mix_host,
        attn_out_host,
        snap_host,
        mixed_host,
        workspace.block.clone(),
        workspace.residual.clone(),
    )
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn diagnostica_step_plan_por_camada() {
    use super::super::device_forward::{hc_plan, upload_f32};
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let hc_count = config.hc_count;
    let cpu = CpuBackend::with_threads(4).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("preload híbrido");

    let prompt: Vec<u32> = (0..1)
        .map(|i| ((i * 7 + 1) % config.n_vocab) as u32)
        .collect();
    let mut cache_cpu = Qwen4Cache::new(&config, 128).expect("cache cpu");
    let mut cache_plan = Qwen4Cache::new(&config, 128).expect("cache plano");
    let out = model
        .forward_tokens(&cpu, &prompt, &mut cache_cpu)
        .expect("prefill cpu");
    model
        .forward_tokens(&cpu, &prompt, &mut cache_plan)
        .expect("prefill plano");
    let last = &out[out.len() - n_embd..];
    let logits = model.logits(&cpu, last).expect("logits");
    let mut token = logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 { (i, v) } else { best }
        })
        .0 as u32;

    for passo in 0..2u32 {
        // Caminho CPU (cópia de `step`).
        let mut ws_cpu = model.workspace().expect("ws cpu");
        cpu.embedding(
            &model.weights.token_embd,
            token as usize,
            &mut ws_cpu.embedding,
        )
        .expect("emb");
        let emb = ws_cpu.embedding.as_f32().expect("F32").to_vec();
        ws_cpu.residual.clear();
        for _ in 0..hc_count {
            ws_cpu.residual.extend_from_slice(&emb);
        }
        let mut resid_cpu: Vec<Vec<f32>> = Vec::new();
        let mut stages_cpu: Vec<EstagiosCamada> = Vec::new();
        // Estágios por camada: (mixed attn, attn out, snap, mixed ffn, moe out).
        let mut ple_cpu: Vec<Vec<f32>> = Vec::new();
        for index in 0..config.n_layers {
            if let Some(ple) = &model.weights.ple {
                if ple.layer() == index {
                    ws_cpu.residual = ple
                        .forward_token(&cpu, &ws_cpu.residual, token, &mut cache_cpu)
                        .expect("ple");
                }
            }
            ple_cpu.push(ws_cpu.residual.clone());
            let block = &model.weights.blocks[index];
            block
                .attn_mix
                .mix(
                    &cpu,
                    &ws_cpu.residual,
                    &mut ws_cpu.mixed,
                    Some(&mut ws_cpu.inject),
                    &mut ws_cpu.hc,
                )
                .expect("mix");
            let mixed_attn_cpu = ws_cpu.mixed.clone();
            ws_cpu.block = match &block.attn {
                AttentionWeights::Qsa(layer) => layer
                    .forward_token(&cpu, &ws_cpu.mixed, &mut cache_cpu)
                    .expect("qsa"),
                AttentionWeights::Delta(layer) => layer
                    .forward_token(&cpu, &ws_cpu.mixed, &mut cache_cpu)
                    .expect("delta"),
            };
            let attn_cpu = ws_cpu.block.clone();
            hc::combine(&mut ws_cpu.residual, &ws_cpu.block, &ws_cpu.inject, n_embd).expect("comb");
            let snap_cpu = ws_cpu.residual.clone();
            block
                .ffn_mix
                .mix(
                    &cpu,
                    &ws_cpu.residual,
                    &mut ws_cpu.mixed,
                    Some(&mut ws_cpu.inject),
                    &mut ws_cpu.hc,
                )
                .expect("mix ffn");
            let mixed_ffn_cpu = ws_cpu.mixed.clone();
            block
                .ffn
                .forward(
                    &cpu,
                    &ws_cpu.mixed,
                    &mut ws_cpu.block,
                    &mut ws_cpu.moe[index],
                )
                .expect("moe");
            let moe_cpu = ws_cpu.block.clone();
            hc::combine(&mut ws_cpu.residual, &ws_cpu.block, &ws_cpu.inject, n_embd).expect("comb");
            stages_cpu.push((mixed_attn_cpu, attn_cpu, snap_cpu, mixed_ffn_cpu, moe_cpu));
            resid_cpu.push(ws_cpu.residual.clone());
        }
        model
            .weights
            .head
            .mix(
                &cpu,
                &ws_cpu.residual,
                &mut ws_cpu.hidden,
                None,
                &mut ws_cpu.hc,
            )
            .expect("head");

        // Caminho plano (cópia de `step_plan`).
        let mut ws_plan = model.workspace().expect("ws plano");
        cpu.embedding(
            &model.weights.token_embd,
            token as usize,
            &mut ws_plan.embedding,
        )
        .expect("emb");
        let emb = ws_plan.embedding.as_f32().expect("F32").to_vec();
        ws_plan.residual.clear();
        for _ in 0..hc_count {
            ws_plan.residual.extend_from_slice(&emb);
        }
        let mut pending: Option<(Vec<f32>, Vec<f32>)> = None;
        for index in 0..config.n_layers {
            if config.is_ple(index) {
                if let Some((block_moe, inject)) = pending.take() {
                    hc::combine(&mut ws_plan.residual, &block_moe, &inject, n_embd).expect("comb");
                }
                let ple = model.weights.ple.as_ref().expect("ple");
                ws_plan.residual = ple
                    .forward_token(&cpu, &ws_plan.residual, token, &mut cache_plan)
                    .expect("ple");
                let d = max_abs(&ws_plan.residual, &ple_cpu[index]);
                println!(
                    "  camada {index} pos-PLE: dif {d:.3e} | max|ref| {:.3e}",
                    max_mag(&ple_cpu[index])
                );
            }
            let block = &model.weights.blocks[index];
            match &block.attn {
                AttentionWeights::Qsa(layer) => {
                    if let Some((block_moe, inject)) = pending.take() {
                        hc::combine(&mut ws_plan.residual, &block_moe, &inject, n_embd)
                            .expect("comb");
                    }
                    block
                        .attn_mix
                        .mix(
                            &cpu,
                            &ws_plan.residual,
                            &mut ws_plan.mixed,
                            Some(&mut ws_plan.inject),
                            &mut ws_plan.hc,
                        )
                        .expect("mix");
                    ws_plan.block = layer
                        .forward_token(&cpu, &ws_plan.mixed, &mut cache_plan)
                        .expect("qsa");
                    hc::combine(
                        &mut ws_plan.residual,
                        &ws_plan.block,
                        &ws_plan.inject,
                        n_embd,
                    )
                    .expect("comb");
                    block
                        .ffn_mix
                        .mix(
                            &cpu,
                            &ws_plan.residual,
                            &mut ws_plan.mixed,
                            Some(&mut ws_plan.inject),
                            &mut ws_plan.hc,
                        )
                        .expect("mix ffn");
                    block
                        .ffn
                        .forward(
                            &cpu,
                            &ws_plan.mixed,
                            &mut ws_plan.block,
                            &mut ws_plan.moe[index],
                        )
                        .expect("moe");
                    hc::combine(
                        &mut ws_plan.residual,
                        &ws_plan.block,
                        &ws_plan.inject,
                        n_embd,
                    )
                    .expect("comb");
                }
                AttentionWeights::Delta(_) => {
                    let next_needs_host = index + 1 < config.n_layers
                        && (!config.is_recurrent(index + 1) || config.is_ple(index + 1));
                    let (m_attn, a_out, snap, m_ffn, moe, _) = camada_delta_plano(
                        &model,
                        &cpu,
                        &gpu,
                        index,
                        &mut cache_plan,
                        &mut ws_plan,
                        &mut pending,
                        next_needs_host,
                    );
                    let est = &stages_cpu[index];
                    let rel = |a: &[f32], b: &[f32]| {
                        let d = max_abs(a, b);
                        let m = max_mag(b).max(1e-30);
                        format!("{d:.2e} ({:.2e})", d / m)
                    };
                    println!(
                        "  camada {index} estagios: mix {} | attn {} | snap {} | ffnmix {} | moe {}",
                        rel(&m_attn, &est.0),
                        rel(&a_out, &est.1),
                        rel(&snap, &est.2),
                        rel(&m_ffn, &est.3),
                        rel(&moe, &est.4),
                    );
                    if index < 3 || index == 4 {
                        let router = crate::weights::load_tensor(
                            &set,
                            &format!("blk.{index}.ffn_gate_inp.weight"),
                            &[config.n_expert, n_embd],
                        )
                        .expect("router");
                        let route = |mixed: &[f32]| -> Vec<(usize, f32)> {
                            let t = Tensor::from_f32(Shape::new(vec![n_embd]), mixed.to_vec())
                                .expect("t");
                            let mut out =
                                Tensor::zeros_f32(Shape::new(vec![config.n_expert])).expect("out");
                            cpu.mat_vec(&router, &t, &mut out).expect("router matvec");
                            let logits = out.as_f32().expect("F32").to_vec();
                            let mut idx: Vec<usize> = (0..logits.len()).collect();
                            idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
                            idx.iter()
                                .take(config.n_expert_used + 1)
                                .map(|&i| (i, logits[i]))
                                .collect()
                        };
                        println!("    rota cpu : {:?}", route(&est.3));
                        println!("    rota plan: {:?}", route(&m_ffn));
                        // CPU rodando na entrada exata do plano: separa bug de
                        // amplificação pela sensibilidade da quantização.
                        let mut mixed_plan_in_cpu = vec![0.0f32; n_embd];
                        let mut inject_tmp = vec![0.0f32; hc_count];
                        block
                            .ffn_mix
                            .mix(
                                &cpu,
                                &snap,
                                &mut mixed_plan_in_cpu,
                                Some(&mut inject_tmp),
                                &mut ws_cpu.hc,
                            )
                            .expect("mix cpu na entrada do plano");
                        println!(
                            "    ffnmix(entrada plano) cpu x plano: dif {:.3e} rel {:.3e}",
                            max_abs(&m_ffn, &mixed_plan_in_cpu),
                            max_abs(&m_ffn, &mixed_plan_in_cpu) / max_mag(&mixed_plan_in_cpu)
                        );
                        let mut mixed_attn_plan_in_cpu = vec![0.0f32; n_embd];
                        block
                            .attn_mix
                            .mix(
                                &cpu,
                                &ple_cpu[index],
                                &mut mixed_attn_plan_in_cpu,
                                Some(&mut inject_tmp),
                                &mut ws_cpu.hc,
                            )
                            .expect("mix attn cpu na entrada do plano");
                        println!(
                            "    attnmix(entrada cpu) cpu x plano: dif {:.3e} rel {:.3e}",
                            max_abs(&m_attn, &mixed_attn_plan_in_cpu),
                            max_abs(&m_attn, &mixed_attn_plan_in_cpu)
                                / max_mag(&mixed_attn_plan_in_cpu)
                        );
                        if index == 1 {
                            // Sensibilidade do mix da FFN no próprio CPU: quão
                            // diferente fica com a entrada do plano (diff 1.8e-5)?
                            let norm = block.ffn_mix.norm_tensor().as_f32().expect("F32");
                            let eps = block.ffn_mix.epsilon();
                            let mut xn_a = vec![0.0f32; hc_count * n_embd];
                            let mut xn_b = vec![0.0f32; hc_count * n_embd];
                            super::super::math::grouped_rms_norm(
                                &est.2, norm, n_embd, eps, &mut xn_a,
                            );
                            super::super::math::grouped_rms_norm(
                                &snap, norm, n_embd, eps, &mut xn_b,
                            );
                            println!(
                                "    [cpu] xn: dif {:.3e} rel {:.3e} | max|xn| {:.3e}",
                                max_abs(&xn_a, &xn_b),
                                max_abs(&xn_a, &xn_b) / max_mag(&xn_a),
                                max_mag(&xn_a)
                            );
                            let mut blocos_dif = 0usize;
                            let mut quants_dif = 0usize;
                            let mut amax_min = f32::INFINITY;
                            for (ba, bb) in xn_a.chunks_exact(32).zip(xn_b.chunks_exact(32)) {
                                let amax = ba.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                                amax_min = amax_min.min(amax);
                                let mut ca = [0.0f32; 32];
                                let mut cb = [0.0f32; 32];
                                ca.copy_from_slice(ba);
                                cb.copy_from_slice(bb);
                                let mut oa = [0u8; 34];
                                let mut ob = [0u8; 34];
                                lobster_core_quant::q8_0::quantize_block(&ca, &mut oa);
                                lobster_core_quant::q8_0::quantize_block(&cb, &mut ob);
                                if oa != ob {
                                    blocos_dif += 1;
                                    quants_dif += oa[2..]
                                        .iter()
                                        .zip(&ob[2..])
                                        .filter(|(x, y)| x != y)
                                        .count();
                                }
                            }
                            println!(
                                "    [cpu] xn quant: blocos diferentes {blocos_dif}/{} | quants diferentes {quants_dif} | amax_min {amax_min:.3e}",
                                xn_a.len() / 32
                            );
                            let t_a =
                                Tensor::from_f32(Shape::new(vec![hc_count * n_embd]), xn_a.clone())
                                    .expect("t");
                            let t_b =
                                Tensor::from_f32(Shape::new(vec![hc_count * n_embd]), xn_b.clone())
                                    .expect("t");
                            let low = block.ffn_mix.low_rank();
                            let da =
                                linear_cpu(&cpu, block.ffn_mix.down_weight(), &t_a, low + hc_count);
                            let db =
                                linear_cpu(&cpu, block.ffn_mix.down_weight(), &t_b, low + hc_count);
                            println!(
                                "    [cpu] down(xn): dif {:.3e} rel {:.3e} | max|d| {:.3e}",
                                max_abs(&da, &db),
                                max_abs(&da, &db) / max_mag(&da),
                                max_mag(&da)
                            );
                            let inv_hc = 1.0 / hc_count as f32;
                            let la: Vec<f32> = da[..low].iter().map(|v| silu(v * inv_hc)).collect();
                            let lb: Vec<f32> = db[..low].iter().map(|v| silu(v * inv_hc)).collect();
                            println!(
                                "    [cpu] lo: dif {:.3e} rel {:.3e} | max|lo| {:.3e}",
                                max_abs(&la, &lb),
                                max_abs(&la, &lb) / max_mag(&la),
                                max_mag(&la)
                            );
                            let mut ql_dif = 0usize;
                            for (ba, bb) in la.chunks_exact(32).zip(lb.chunks_exact(32)) {
                                let mut ca = [0.0f32; 32];
                                let mut cb = [0.0f32; 32];
                                ca.copy_from_slice(ba);
                                cb.copy_from_slice(bb);
                                let mut oa = [0u8; 34];
                                let mut ob = [0u8; 34];
                                lobster_core_quant::q8_0::quantize_block(&ca, &mut oa);
                                lobster_core_quant::q8_0::quantize_block(&cb, &mut ob);
                                if oa != ob {
                                    ql_dif += 1;
                                }
                            }
                            println!(
                                "    [cpu] lo quant: blocos diferentes {ql_dif}/{}",
                                la.len() / 32
                            );
                            let ta =
                                Tensor::from_f32(Shape::new(vec![low]), la.clone()).expect("t");
                            let tb =
                                Tensor::from_f32(Shape::new(vec![low]), lb.clone()).expect("t");
                            let ga =
                                linear_cpu(&cpu, block.ffn_mix.up_weight(), &ta, hc_count * n_embd);
                            let gb =
                                linear_cpu(&cpu, block.ffn_mix.up_weight(), &tb, hc_count * n_embd);
                            println!(
                                "    [cpu] up(lo): dif {:.3e} rel {:.3e} | max|g| {:.3e}",
                                max_abs(&ga, &gb),
                                max_abs(&ga, &gb) / max_mag(&ga),
                                max_mag(&ga)
                            );
                        }
                    }
                }
            }
            let dif = max_abs(&ws_plan.residual, &resid_cpu[index]);
            let mag = max_mag(&resid_cpu[index]);
            println!(
                "camada {index:2} ({:5}): dif {dif:.3e} | max|ref| {mag:.3e} | rel {:.3e}",
                match &block.attn {
                    AttentionWeights::Qsa(_) => "qsa",
                    AttentionWeights::Delta(_) => "delta",
                },
                dif / mag.max(1e-30),
            );
        }
        // Cabeça no plano.
        let mut plan = gpu.begin_device_plan().expect("plano").expect("plano");
        let residual =
            super::super::device_forward::alloc(&mut *plan, &[hc_count, n_embd]).expect("a");
        upload_f32(&mut *plan, residual, &[hc_count, n_embd], &ws_plan.residual).expect("up");
        if let Some((block_moe, inject)) = pending.take() {
            let block_id = super::super::device_forward::alloc(&mut *plan, &[n_embd]).expect("a");
            upload_f32(&mut *plan, block_id, &[n_embd], &block_moe).expect("up");
            let inject_id =
                super::super::device_forward::alloc(&mut *plan, &[hc_count]).expect("a");
            upload_f32(&mut *plan, inject_id, &[hc_count], &inject).expect("up");
            plan.hc_combine(residual, block_id, inject_id, n_embd)
                .expect("comb");
        }
        let head = hc_plan::mix(&mut *plan, &model.weights.head, residual).expect("head");
        plan.request_readback(head.mixed).expect("rb");
        plan.commit().expect("commit");
        let mut hidden_plan = vec![0.0f32; n_embd];
        {
            let mut buf = Tensor::zeros_f32(Shape::new(vec![n_embd])).expect("buf");
            plan.read_output(head.mixed, &mut buf).expect("ler");
            hidden_plan.copy_from_slice(buf.as_f32().expect("F32"));
        }
        relatorio("hidden", &hidden_plan, &ws_cpu.hidden);
        let logits_passo = model.logits(&cpu, &ws_cpu.hidden).expect("logits passo");
        token = argmax_simples(&logits_passo);
        cache_cpu.advance().expect("avançar cpu");
        cache_plan.advance().expect("avançar plano");
        // Diagnóstico: puxa o estado do dispositivo ao host; se o passo
        // seguinte (com upload do estado puxado) bater com o CPU, o problema
        // é o reuso do buffer em lugar entre planos.
        super::super::device_forward::pull_delta_state(&model, &gpu, &mut cache_plan)
            .expect("pull de diagnóstico");
        println!("=== fim do passo {passo} ===");
    }
}

// Conta bits diferentes entre dois vetores e devolve (elementos diferentes, max ULP).
fn bits_diff(a: &[f32], b: &[f32]) -> (usize, u32) {
    let mut n = 0usize;
    let mut max_ulp = 0u32;
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            n += 1;
            let (ix, iy) = (x.to_bits() as i32, y.to_bits() as i32);
            let d = if (ix < 0) == (iy < 0) {
                (ix - iy).unsigned_abs()
            } else {
                // Sinais diferentes: conta os bits de magnitude.
                (x.abs().to_bits() as i64 - y.abs().to_bits() as i64).unsigned_abs() as u32
            };
            max_ulp = max_ulp.max(d);
        }
    }
    (n, max_ulp)
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn diagnostica_mix_plano_bits() {
    use super::super::device_forward::alloc;
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let hc = config.hc_count;
    let cpu = CpuBackend::with_threads(4).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("preload híbrido");

    let mut ws = model.workspace().expect("ws");
    cpu.embedding(&model.weights.token_embd, 198, &mut ws.embedding)
        .expect("emb");
    let emb = ws.embedding.as_f32().expect("F32").to_vec();
    let mut residual = Vec::with_capacity(hc * n_embd);
    for _ in 0..hc {
        residual.extend_from_slice(&emb);
    }
    let mixer = &model.weights.blocks[0].attn_mix;
    let inv_hc = 1.0 / hc as f32;
    let low = mixer.low_rank();
    // CPU.
    let mut xn_cpu = vec![0.0f32; hc * n_embd];
    let norm = mixer.norm_tensor().as_f32().expect("norm");
    super::super::math::grouped_rms_norm(&residual, norm, n_embd, mixer.epsilon(), &mut xn_cpu);
    let xn_t = Tensor::from_f32(Shape::new(vec![hc * n_embd]), xn_cpu.clone()).expect("t");
    let down_cpu = linear_cpu(&cpu, mixer.down_weight(), &xn_t, low + hc);
    let lo_in_cpu = down_cpu[..low].to_vec();
    let inject_raw_cpu = down_cpu[low..].to_vec();
    let inject_cpu: Vec<f32> = inject_raw_cpu.iter().map(|v| v * inv_hc).collect();
    let lo_cpu: Vec<f32> = lo_in_cpu
        .iter()
        .map(|v| super::super::math::silu(*v * inv_hc))
        .collect();
    let lo_t = Tensor::from_f32(Shape::new(vec![low]), lo_cpu.clone()).expect("t");
    let gate_cpu = linear_cpu(&cpu, mixer.up_weight(), &lo_t, hc * n_embd);
    let mut mixed_cpu = vec![0.0f32; n_embd];
    // SAFETY: AVX2 disponível na máquina de teste; buffers completos.
    unsafe {
        super::super::simd::sigmoid_mix(&xn_cpu, &gate_cpu, hc, n_embd, inv_hc, &mut mixed_cpu);
    }

    // Plano.
    let mut plan = gpu.begin_device_plan().expect("plano").expect("plano");
    let residual_id = upload_f32_tensor(&mut *plan, &[hc, n_embd], &residual);
    let xn_id = alloc(&mut *plan, &[hc, n_embd]).expect("a");
    plan.rms_norm_grouped(
        residual_id,
        mixer.norm_tensor(),
        n_embd,
        mixer.epsilon(),
        xn_id,
    )
    .expect("norm");
    plan.reshape(xn_id, Shape::new(vec![hc * n_embd]))
        .expect("reshape");
    let down_id = alloc(&mut *plan, &[low + hc]).expect("a");
    plan.mat_vec(mixer.down_weight(), xn_id, down_id)
        .expect("down");
    let lo_in_id = alloc(&mut *plan, &[low]).expect("a");
    plan.copy_region(down_id, 0, lo_in_id, 0, low * 4)
        .expect("copy");
    let inject_raw_id = alloc(&mut *plan, &[hc]).expect("a");
    plan.copy_region(down_id, low * 4, inject_raw_id, 0, hc * 4)
        .expect("copy");
    let inject_id = alloc(&mut *plan, &[hc]).expect("a");
    plan.scale(inject_raw_id, inv_hc, inject_id).expect("scale");
    let lo_id = alloc(&mut *plan, &[low]).expect("a");
    plan.silu_scaled(lo_in_id, inv_hc, lo_id).expect("silu");
    let gate_id = alloc(&mut *plan, &[hc * n_embd]).expect("a");
    plan.mat_vec(mixer.up_weight(), lo_id, gate_id).expect("up");
    let mixed_id = alloc(&mut *plan, &[n_embd]).expect("a");
    plan.hc_sigmoid_mix(xn_id, gate_id, hc, n_embd, inv_hc, mixed_id)
        .expect("mix");
    for id in [
        xn_id,
        lo_in_id,
        inject_raw_id,
        inject_id,
        lo_id,
        gate_id,
        mixed_id,
    ] {
        plan.request_readback(id).expect("rb");
    }
    plan.commit().expect("commit");
    let xn_p = ler(&mut *plan, xn_id, hc * n_embd);
    let lo_in_p = ler(&mut *plan, lo_in_id, low);
    let inject_raw_p = ler(&mut *plan, inject_raw_id, hc);
    let inject_p = ler(&mut *plan, inject_id, hc);
    let lo_p = ler(&mut *plan, lo_id, low);
    let gate_p = ler(&mut *plan, gate_id, hc * n_embd);
    let mixed_p = ler(&mut *plan, mixed_id, n_embd);
    let show = |nome: &str, p: &[f32], c: &[f32]| {
        let (n, ulp) = bits_diff(p, c);
        let dif = max_abs(p, c);
        println!(
            "{nome:<12}: bits dif {n}/{} | max ULP {ulp} | max|dif| {dif:.3e} | max|ref| {:.3e}",
            p.len(),
            max_mag(c)
        );
    };
    show("xn", &xn_p, &xn_cpu);
    show("down lo_in", &lo_in_p, &lo_in_cpu);
    show("inject_raw", &inject_raw_p, &inject_raw_cpu);
    show("inject", &inject_p, &inject_cpu);
    show("lo", &lo_p, &lo_cpu);
    show("gate", &gate_p, &gate_cpu);
    show("mixed", &mixed_p, &mixed_cpu);
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn diagnostica_estado_apos_um_passo() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let n_embd = config.n_embd;
    let cpu = CpuBackend::with_threads(4).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    model.preload_hybrid(&cpu, &gpu).expect("preload híbrido");
    let prompt: Vec<u32> = (0..4u32)
        .map(|i| (i * 7 + 1) % config.n_vocab as u32)
        .collect();
    let mut cache_hib = Qwen4Cache::new(&config, 64).expect("cache hib");
    let mut cache_cpu = Qwen4Cache::new(&config, 64).expect("cache cpu");
    let out_h = model
        .forward_tokens_hybrid(&cpu, &gpu, &prompt, &mut cache_hib)
        .expect("prefill hib");
    let out_c = model
        .forward_tokens(&cpu, &prompt, &mut cache_cpu)
        .expect("prefill cpu");
    assert_eq!(out_h, out_c, "prefill deve ser idêntico");
    let last = &out_c[out_c.len() - n_embd..];
    let logits = model.logits(&cpu, last).expect("logits");
    let token = argmax_simples(&logits);
    // Passo 0 nos dois caminhos (estado persiste no dispositivo no híbrido).
    let h_hib = model
        .forward_tokens_hybrid(&cpu, &gpu, &[token], &mut cache_hib)
        .expect("passo hib");
    let h_cpu = model
        .forward_tokens(&cpu, &[token], &mut cache_cpu)
        .expect("passo cpu");
    println!("passo0 dif oculto {:.3e}", max_abs(&h_hib, &h_cpu));
    // Traz o estado do dispositivo ao host e compara com o CPU.
    super::super::device_forward::pull_delta_state(&model, &gpu, &mut cache_hib).expect("pull");
    for index in 0..config.n_layers {
        if !config.is_recurrent(index) {
            continue;
        }
        let (hist_h, state_h, hist_c, state_c) = {
            let d_h = cache_hib.delta_mut(index).expect("delta hib");
            let d_c = cache_cpu.delta_mut(index).expect("delta cpu");
            (
                d_h.history().to_vec(),
                d_h.state().to_vec(),
                d_c.history().to_vec(),
                d_c.state().to_vec(),
            )
        };
        let dh = max_abs(&hist_h, &hist_c);
        let ds = max_abs(&state_h, &state_c);
        let nh = hist_h
            .iter()
            .zip(&hist_c)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let ns = state_h
            .iter()
            .zip(&state_c)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if dh != 0.0 || ds != 0.0 {
            println!(
                "camada {index}: hist dif {dh:.3e} ({nh}/{}) | estado dif {ds:.3e} ({ns}/{})",
                hist_h.len(),
                state_h.len()
            );
        }
    }
    println!("comparação de estado concluída");
    // Passo 1 pelo caminho de upload (o pull marcou o host como válido):
    // se este bater com o CPU e o cenário B não, o reuso no attach está errado.
    let last1 = &h_cpu[h_cpu.len() - n_embd..];
    let token2 = argmax_simples(&model.logits(&cpu, last1).expect("logits1"));
    let h1_hib = model
        .forward_tokens_hybrid(&cpu, &gpu, &[token2], &mut cache_hib)
        .expect("passo1 hib upload");
    let h1_cpu = model
        .forward_tokens(&cpu, &[token2], &mut cache_cpu)
        .expect("passo1 cpu");
    println!(
        "passo1 (upload) dif oculto {:.3e}",
        max_abs(&h1_hib, &h1_cpu)
    );
    // Cenário B: caches novos, dois passos sem pull entre eles.
    let mut cache_hib2 = Qwen4Cache::new(&config, 64).expect("cache hib2");
    let mut cache_cpu2 = Qwen4Cache::new(&config, 64).expect("cache cpu2");
    model
        .forward_tokens_hybrid(&cpu, &gpu, &prompt, &mut cache_hib2)
        .expect("prefill hib2");
    let out_c2 = model
        .forward_tokens(&cpu, &prompt, &mut cache_cpu2)
        .expect("prefill cpu2");
    let last2 = &out_c2[out_c2.len() - n_embd..];
    let token_b = argmax_simples(&model.logits(&cpu, last2).expect("logits b"));
    let hb0 = model
        .forward_tokens_hybrid(&cpu, &gpu, &[token_b], &mut cache_hib2)
        .expect("passo0 hib2");
    let hc0 = model
        .forward_tokens(&cpu, &[token_b], &mut cache_cpu2)
        .expect("passo0 cpu2");
    println!("cenário B passo0 dif oculto {:.3e}", max_abs(&hb0, &hc0));
    let last_b = &hc0[hc0.len() - n_embd..];
    let token_b2 = argmax_simples(&model.logits(&cpu, last_b).expect("logits b2"));
    let hb1 = model
        .forward_tokens_hybrid(&cpu, &gpu, &[token_b2], &mut cache_hib2)
        .expect("passo1 hib2");
    let hc1 = model
        .forward_tokens(&cpu, &[token_b2], &mut cache_cpu2)
        .expect("passo1 cpu2");
    println!(
        "cenário B passo1 (sem pull) dif oculto {:.3e}",
        max_abs(&hb1, &hc1)
    );
    super::super::device_forward::pull_delta_state(&model, &gpu, &mut cache_hib2).expect("pull2");
    for index in 0..config.n_layers {
        if !config.is_recurrent(index) {
            continue;
        }
        let (hist_h, state_h, hist_c, state_c) = {
            let d_h = cache_hib2.delta_mut(index).expect("delta hib2");
            let d_c = cache_cpu2.delta_mut(index).expect("delta cpu2");
            (
                d_h.history().to_vec(),
                d_h.state().to_vec(),
                d_c.history().to_vec(),
                d_c.state().to_vec(),
            )
        };
        let dh = max_abs(&hist_h, &hist_c);
        let ds = max_abs(&state_h, &state_c);
        if dh != 0.0 || ds != 0.0 {
            println!("após passo1 camada {index}: hist dif {dh:.3e} | estado dif {ds:.3e}",);
        }
    }
    println!("comparação pós-passo1 concluída");
}

// Índice do maior logit (menor índice em empate).
fn argmax_simples(values: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, &v) in values.iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0 as u32
}

// Aloca e envia um vetor F32 ao plano.
fn upload_f32_tensor(
    plan: &mut dyn lobster_core_backend::DevicePlan,
    dims: &[usize],
    data: &[f32],
) -> lobster_core_backend::DeviceTensorId {
    let id = plan
        .alloc(Shape::new(dims.to_vec()), DType::F32)
        .expect("alloc");
    let host = Tensor::from_f32(Shape::new(dims.to_vec()), data.to_vec()).expect("host");
    plan.upload(id, &host).expect("upload");
    id
}
