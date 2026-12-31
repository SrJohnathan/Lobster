//! Sonda reprodutível do caminho híbrido do Qwen4 (F1 de `docs/qwen4-moe.md`).
//!
//! Mede, no mesmo processo e alternando CPU e híbrido passo a passo:
//! - a latência de uma operação Vulkan isolada (encadeada vs. após 2 ms de
//!   ociosidade da GPU), com pesos Q8_0 das formas reais da delta net;
//! - o custo da cabeça (logits, 248320x2048 Q8_0) na GPU e no CPU;
//! - o tempo por token do decode só-CPU e do híbrido, com mediana e faixa;
//! - as métricas do cache Vulkan (acertos, misses, expulsões) e a paridade de
//!   top-1 entre os dois caminhos.
//!
//! Uso: `cargo run --release -p lobster-llm-runtime --example qwen4_hybrid_probe -- <shard1> [prompt] [passos] [threads] [ctx]`
//!
//! A F3 usa KV q4_0 no cache do host e no dispositivo; `ctx` (padrão 128)
//! dimensiona os buffers residentes — com `ctx=131072` a sonda mede a memória
//! do dispositivo com contexto de 128k.

use std::time::Instant;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};
use lobster_core_vulkan::VulkanBackend;
use lobster_llm_gguf::GgufSet;
use lobster_llm_models::KvCacheDtype;
use lobster_llm_models::qwen4::{Qwen4Cache, Qwen4Model};

/// Mediana e (mínimo, máximo) de uma amostra em milissegundos.
fn mediana(mut valores: Vec<f64>) -> (f64, f64, f64) {
    valores.sort_by(|a, b| a.total_cmp(b));
    let n = valores.len();
    let mediana = if n % 2 == 1 {
        valores[n / 2]
    } else {
        (valores[n / 2 - 1] + valores[n / 2]) / 2.0
    };
    (mediana, valores[0], valores[n - 1])
}

/// Índice do maior valor finito (menor índice em empate).
fn argmax(values: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (index, &value) in values.iter().enumerate() {
        if value.is_finite() && value > best.1 {
            best = (index, value);
        }
    }
    best.0 as u32
}

/// Top-4 (índices ordenados) e margem top-1 − top-2 dos logits.
fn top4_e_margem(logits: &[f32]) -> ([u32; 4], f32) {
    let mut ordem: Vec<usize> = (0..logits.len()).collect();
    ordem.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    let top: [u32; 4] = [0, 1, 2, 3].map(|i| ordem[i] as u32);
    let mut top = top;
    top.sort_unstable();
    (top, logits[ordem[0]] - logits[ordem[1]])
}

/// Um passo de decode pelo caminho híbrido; devolve (ms, oculto).
fn passo_hibrido(
    model: &Qwen4Model,
    cpu: &CpuBackend,
    gpu: &VulkanBackend,
    token: u32,
    cache: &mut Qwen4Cache,
) -> (f64, Vec<f32>) {
    let t = Instant::now();
    let oculto = model
        .forward_tokens_hybrid(cpu, gpu, &[token], cache)
        .expect("decode híbrido");
    (t.elapsed().as_secs_f64() * 1e3, oculto)
}

/// Um passo de decode pelo caminho só-CPU; devolve (ms, oculto).
fn passo_cpu(
    model: &Qwen4Model,
    cpu: &CpuBackend,
    token: u32,
    cache: &mut Qwen4Cache,
) -> (f64, Vec<f32>) {
    let t = Instant::now();
    let oculto = model
        .forward_tokens(cpu, &[token], cache)
        .expect("decode cpu");
    (t.elapsed().as_secs_f64() * 1e3, oculto)
}

/// Último estado oculto (o do token atual) de um lote.
fn ultimo_oculto(oculto: &[f32], n_embd: usize) -> &[f32] {
    &oculto[oculto.len() - n_embd..]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let shard1 = args.get(1).expect("informe o shard 1");
    let prompt_n: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(16);
    let passos: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(8);
    let threads: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(4);
    let ctx: usize = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(128);

    let set = GgufSet::open(shard1).expect("abrir shards");
    let model = Qwen4Model::from_gguf(&set).expect("modelo");
    let config = model.config().clone();
    let (n_vocab, n_embd) = (config.n_vocab, config.n_embd);
    let cpu = CpuBackend::with_threads(threads).expect("cpu");
    let gpu = VulkanBackend::new().expect("vulkan");
    let t = Instant::now();
    model.preload_hybrid(&cpu, &gpu).expect("preload híbrido");
    let preload_s = t.elapsed().as_secs_f64();
    let pre = gpu.metrics();
    println!(
        "preload_hibrido: {preload_s:.2} s | pesos {} ({:.0} MiB) | misses {} | expulsoes {} | dispositivo {:.0} MiB",
        pre.weight_cache_misses,
        pre.weight_cache_bytes as f64 / 1048576.0,
        pre.weight_cache_misses,
        pre.weight_cache_evictions,
        pre.device_memory_bytes as f64 / 1048576.0,
    );

    let prompt: Vec<u32> = (0..prompt_n)
        .map(|i| ((i * 7 + 1) % n_vocab) as u32)
        .collect();
    let mut cache_hib =
        Qwen4Cache::new_with_dtypes(&config, ctx, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache híbrido");
    let mut cache_cpu =
        Qwen4Cache::new_with_dtypes(&config, ctx, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
            .expect("cache cpu");
    let t = Instant::now();
    let oculto_hib = model
        .forward_tokens_hybrid(&cpu, &gpu, &prompt, &mut cache_hib)
        .expect("prefill híbrido");
    let prefill_hib = t.elapsed().as_secs_f64() * 1e3 / prompt_n as f64;
    let t = Instant::now();
    let oculto_cpu = model
        .forward_tokens(&cpu, &prompt, &mut cache_cpu)
        .expect("prefill cpu");
    let prefill_cpu = t.elapsed().as_secs_f64() * 1e3 / prompt_n as f64;
    let dif_prefill = oculto_hib
        .iter()
        .zip(oculto_cpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "prefill (lote no CPU): híbrido {prefill_hib:.1} ms/tok | cpu {prefill_cpu:.1} ms/tok | dif_oculto {dif_prefill:.3e}"
    );

    // Passos alternados: cada token entra nos dois caminhos com o mesmo id.
    // A paridade usa os logits da cabeça no CPU sobre o oculto de cada caminho.
    let mut token = argmax(
        &model
            .logits(&cpu, ultimo_oculto(&oculto_cpu, n_embd))
            .expect("logits"),
    );
    let mut ms_hib = Vec::new();
    let mut ms_cpu = Vec::new();
    let mut difs_pareados = Vec::new();
    let mut top1_iguais = 0usize;
    let mut top4_iguais = 0usize;
    let mut trocas_margem = Vec::new();
    for passo in 0..passos {
        let (tempo_hib, oculto_hib, tempo_cpu, oculto_cpu) = if passo % 2 == 0 {
            let (a, ha) = passo_hibrido(&model, &cpu, &gpu, token, &mut cache_hib);
            let (b, hb) = passo_cpu(&model, &cpu, token, &mut cache_cpu);
            (a, ha, b, hb)
        } else {
            let (b, hb) = passo_cpu(&model, &cpu, token, &mut cache_cpu);
            let (a, ha) = passo_hibrido(&model, &cpu, &gpu, token, &mut cache_hib);
            (a, ha, b, hb)
        };
        ms_hib.push(tempo_hib);
        ms_cpu.push(tempo_cpu);
        difs_pareados.push(tempo_hib - tempo_cpu);
        let logits_hib = model
            .logits(&cpu, ultimo_oculto(&oculto_hib, n_embd))
            .expect("logits híbrido");
        let logits_cpu = model
            .logits(&cpu, ultimo_oculto(&oculto_cpu, n_embd))
            .expect("logits cpu");
        let top_hib = argmax(&logits_hib);
        let top_cpu = argmax(&logits_cpu);
        let (t4_hib, margem_hib) = top4_e_margem(&logits_hib);
        let (t4_cpu, margem_cpu) = top4_e_margem(&logits_cpu);
        let dif = ultimo_oculto(&oculto_hib, n_embd)
            .iter()
            .zip(ultimo_oculto(&oculto_cpu, n_embd).iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if top_hib == top_cpu {
            top1_iguais += 1;
        } else {
            trocas_margem.push(margem_hib.min(margem_cpu));
        }
        if t4_hib == t4_cpu {
            top4_iguais += 1;
        }
        let escala_cpu = ultimo_oculto(&oculto_cpu, n_embd)
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        println!(
            "passo {passo}: híbrido {tempo_hib:.1} ms | cpu {tempo_cpu:.1} ms | top1 {top_hib}/{top_cpu} margem {margem_hib:.3}/{margem_cpu:.3} | top4 {} | dif_oculto {dif:.2e} (max |h| {escala_cpu:.1})",
            if t4_hib == t4_cpu { "igual" } else { "DIFERE" }
        );
        token = top_cpu;
    }
    let (med_hib, min_hib, max_hib) = mediana(ms_hib);
    let (med_cpu, min_cpu, max_cpu) = mediana(ms_cpu);
    let (med_dif, min_dif, max_dif) = mediana(difs_pareados);
    println!(
        "decode ms/tok: híbrido {med_hib:.1} [{min_hib:.1}-{max_hib:.1}] | cpu {med_cpu:.1} [{min_cpu:.1}-{max_cpu:.1}] | diferença pareada {med_dif:+.1} [{min_dif:+.1}-{max_dif:+.1}] ms | top1 iguais {top1_iguais}/{passos} | top4 iguais {top4_iguais}/{passos} | trocas margem {trocas_margem:?}"
    );
    let pos_decode = gpu.metrics();
    println!(
        "metrics decode: acertos {} | misses {} | expulsoes {} | despachos {} | syncs {} | despacho+sync {:.1} ms | upload {:.1} ms | download {:.1} ms",
        pos_decode.weight_cache_hits,
        pos_decode.weight_cache_misses,
        pos_decode.weight_cache_evictions,
        pos_decode.dispatches,
        pos_decode.syncs,
        pos_decode.dispatch_ns as f64 / 1e6,
        pos_decode.upload_ns as f64 / 1e6,
        pos_decode.download_ns as f64 / 1e6,
    );
    println!(
        "memoria do dispositivo (ctx {ctx}): {:.0} MiB | pico {:.0} MiB | pesos {:.0} MiB | buffers {}",
        pos_decode.device_memory_bytes as f64 / 1048576.0,
        pos_decode.peak_device_memory_bytes as f64 / 1048576.0,
        pos_decode.weight_cache_bytes as f64 / 1048576.0,
        pos_decode.buffers_allocated,
    );

    // Cabeça: logits do último estado oculto do caminho CPU.
    let ultimo = ultimo_oculto(&oculto_cpu, n_embd);
    let mut ms_logits_gpu = Vec::new();
    let mut ms_logits_cpu = Vec::new();
    let mut maior_dif_logits = 0.0f32;
    let mut maior_logit = 0.0f32;
    for _ in 0..5 {
        let t = Instant::now();
        let a = model.logits(&gpu, ultimo).expect("logits gpu");
        ms_logits_gpu.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let b = model.logits(&cpu, ultimo).expect("logits cpu");
        ms_logits_cpu.push(t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(argmax(&a), argmax(&b), "top-1 da cabeça divergiu");
        for (x, y) in a.iter().zip(&b) {
            maior_dif_logits = maior_dif_logits.max((x - y).abs());
            maior_logit = maior_logit.max(y.abs());
        }
    }
    println!(
        "logits gpu x cpu: max |dif| {maior_dif_logits:.3e} (max |logit| {maior_logit:.3e}, rel {:.2e})",
        maior_dif_logits / maior_logit
    );

    // Pesos reais: Q8_0 do blk.0 (qkv 12288x2048 e ssm_out 4096x2048) contra o
    // CPU bruto (sem repack, como no preload híbrido) e contra o CPU repackado.
    let pseudo_vec = |n: usize, escala: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as f32 * 12.9898).sin() * 43758.547;
                (x - x.floor() - 0.5) * escala
            })
            .collect()
    };
    for nome in ["blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight"] {
        let (_, info) = set.find_tensor(nome).expect("tensor real");
        let dims: Vec<usize> = info.dims().iter().rev().map(|&d| d as usize).collect();
        let (rows, cols) = (dims[0], dims[1]);
        let bytes = set.tensor_data(nome).expect("dados reais");
        let peso =
            Tensor::from_quantized(DType::Q8_0, Shape::new(vec![rows, cols]), bytes.to_vec())
                .expect("tensor Q8_0 real");
        let entrada_real =
            Tensor::from_f32(Shape::new(vec![cols]), pseudo_vec(cols, 2.0)).expect("entrada");
        let mut og = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saida gpu");
        let mut oc = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saida cpu");
        let mut op = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saida cpu packed");
        gpu.mat_vec(&peso, &entrada_real, &mut og).expect("gpu");
        cpu.mat_vec(&peso, &entrada_real, &mut oc).expect("cpu");
        let cpu_packed = CpuBackend::with_threads(threads).expect("cpu packed");
        cpu_packed
            .preload_linear_weights(&[&peso])
            .expect("preload packed");
        cpu_packed
            .mat_vec(&peso, &entrada_real, &mut op)
            .expect("cpu packed");
        let mut dif_bruto = 0.0f32;
        let mut dif_pack = 0.0f32;
        let mut dif_cpu = 0.0f32;
        let mut maior_saida = 0.0f32;
        for i in 0..rows {
            let g = og.as_f32().unwrap()[i];
            let c = oc.as_f32().unwrap()[i];
            let p = op.as_f32().unwrap()[i];
            dif_bruto = dif_bruto.max((g - c).abs());
            dif_pack = dif_pack.max((g - p).abs());
            dif_cpu = dif_cpu.max((c - p).abs());
            maior_saida = maior_saida.max(c.abs());
        }
        println!(
            "peso real {nome} ({rows}x{cols}): |gpu-cpu| {dif_bruto:.3e} | |gpu-packed| {dif_pack:.3e} | |cpu-packed| {dif_cpu:.3e} (max |y| {maior_saida:.3e})"
        );
    }
    let (med_lg, min_lg, max_lg) = mediana(ms_logits_gpu);
    let (med_lc, min_lc, max_lc) = mediana(ms_logits_cpu);
    println!(
        "cabeca (logits): gpu {med_lg:.1} [{min_lg:.1}-{max_lg:.1}] ms | cpu {med_lc:.1} [{min_lc:.1}-{max_lc:.1}] ms"
    );

    // Micro: 30 pares de pesos Q8_0 com as formas reais da delta net.
    // Escala f16 = 0,01 (0x211F) e quants pseudoaleatórios em cada bloco.
    let make = |rows: usize, cols: usize| -> Tensor {
        let blocos = rows * cols / 32;
        let mut dados = vec![0u8; blocos * 34];
        let mut estado = 0x9e3779b97f4a7c15u64;
        for bloco in 0..blocos {
            let base = bloco * 34;
            dados[base] = 0x1f;
            dados[base + 1] = 0x21;
            for k in 0..32 {
                estado = estado.wrapping_mul(6364136223846793005).wrapping_add(1);
                dados[base + 2 + k] = (estado >> 56) as u8;
            }
        }
        Tensor::from_quantized(DType::Q8_0, Shape::new(vec![rows, cols]), dados)
            .expect("peso sintético")
    };
    let qkv: Vec<Tensor> = (0..30).map(|_| make(12288, 2048)).collect();
    let saida: Vec<Tensor> = (0..30).map(|_| make(4096, 2048)).collect();
    let mut refs: Vec<&Tensor> = Vec::new();
    refs.extend(qkv.iter());
    refs.extend(saida.iter());
    gpu.preload_weights(&refs).expect("preload sintético");
    let entrada = Tensor::from_f32(Shape::new(vec![2048]), vec![0.01f32; 2048]).expect("entrada");
    let mut out_qkv = Tensor::zeros_f32(Shape::new(vec![12288])).expect("saída qkv");
    let mut out_saida = Tensor::zeros_f32(Shape::new(vec![4096])).expect("saída");
    // Precisão do kernel Q8_0: GPU (ativação F32) contra CPU (padrão inteiro).
    let pseudo: Vec<f32> = (0..2048)
        .map(|i| {
            let x = (i as f32 * 12.9898).sin() * 43758.547;
            (x - x.floor() - 0.5) * 0.2
        })
        .collect();
    let entrada_pseudo = Tensor::from_f32(Shape::new(vec![2048]), pseudo).expect("entrada pseudo");
    let mut out_gpu = Tensor::zeros_f32(Shape::new(vec![12288])).expect("saída gpu");
    let mut out_cpu = Tensor::zeros_f32(Shape::new(vec![12288])).expect("saída cpu");
    gpu.mat_vec(&qkv[0], &entrada_pseudo, &mut out_gpu)
        .expect("qkv gpu");
    cpu.mat_vec(&qkv[0], &entrada_pseudo, &mut out_cpu)
        .expect("qkv cpu");
    let (mut maior_dif, mut maior_val) = (0.0f32, 0.0f32);
    for (a, b) in out_gpu
        .as_f32()
        .unwrap()
        .iter()
        .zip(out_cpu.as_f32().unwrap())
    {
        maior_dif = maior_dif.max((a - b).abs());
        maior_val = maior_val.max(a.abs());
    }
    println!(
        "kernel Q8_0 12288x2048: max |gpu-cpu| {maior_dif:.3e} (max |y| {maior_val:.3e}, rel {:.2e})",
        maior_dif / maior_val
    );
    for i in 0..3 {
        gpu.mat_vec(&qkv[i], &entrada, &mut out_qkv)
            .expect("aquece qkv");
        gpu.mat_vec(&saida[i], &entrada, &mut out_saida)
            .expect("aquece saída");
    }
    let mut encadeado = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        for i in 0..30 {
            gpu.mat_vec(&qkv[i], &entrada, &mut out_qkv).expect("qkv");
            gpu.mat_vec(&saida[i], &entrada, &mut out_saida)
                .expect("saída");
        }
        encadeado.push(t.elapsed().as_secs_f64() * 1e3 / 60.0);
    }
    let mut com_gap = Vec::new();
    for _ in 0..3 {
        let mut soma = 0.0;
        for i in 0..30 {
            let t = Instant::now();
            gpu.mat_vec(&qkv[i], &entrada, &mut out_qkv).expect("qkv");
            soma += t.elapsed().as_secs_f64() * 1e3;
            let inicio = Instant::now();
            while inicio.elapsed().as_secs_f64() < 0.002 {}
            let t = Instant::now();
            gpu.mat_vec(&saida[i], &entrada, &mut out_saida)
                .expect("saída");
            soma += t.elapsed().as_secs_f64() * 1e3;
            let inicio = Instant::now();
            while inicio.elapsed().as_secs_f64() < 0.002 {}
        }
        com_gap.push(soma / 60.0);
    }
    let (med_enc, min_enc, max_enc) = mediana(encadeado);
    let (med_gap, min_gap, max_gap) = mediana(com_gap);
    println!(
        "micro op Vulkan (Q8_0 12288x2048 e 4096x2048): encadeada {med_enc:.3} [{min_enc:.3}-{max_enc:.3}] ms | após 2 ms ociosa {med_gap:.3} [{min_gap:.3}-{max_gap:.3}] ms"
    );
}
