//! Validação opt-in do caminho especulativo greedy MTP do Qwen4 real, no CPU
//! e no caminho híbrido Vulkan (rascunho no plano residente).
//!
//! Requer os shards reais:
//! `LOBSTER_QWEN4_SHARD1=<primeiro-shard> cargo test -p lobster-llm-runtime --release --test qwen4_mtp -- --ignored`.

use std::path::PathBuf;

use lobster_llm_gguf::GgufSet;
use lobster_llm_runtime::{BackendKind, GenerationConfig, Runtime, SampledToken};

fn shard1_path() -> PathBuf {
    std::env::var_os("LOBSTER_QWEN4_SHARD1")
        .map(PathBuf::from)
        .expect("defina LOBSTER_QWEN4_SHARD1 com o primeiro shard")
}

fn set_mtp(enabled: bool) {
    // SAFETY: o teste é ignorado e roda isolado em seu próprio processo; a
    // variável só controla o caminho especulativo lido pelo runtime.
    unsafe {
        std::env::set_var("LOBSTER_QWEN4_MTP", if enabled { "1" } else { "0" });
    }
}

// Gera greedy simples e, opcionalmente, coleta logprobs no mesmo caminho.
fn run(
    runtime: &Runtime,
    prompt: &[u32],
    max: usize,
    with_logprobs: bool,
) -> (Vec<u32>, Vec<SampledToken>) {
    let mut session = runtime.new_session(256).expect("sessão");
    let config = GenerationConfig::greedy(max, None);
    let mut generated = Vec::new();
    let mut sampled = Vec::new();
    if with_logprobs {
        runtime
            .generate_with_logprobs(&mut session, prompt, &config, 5, |token| {
                generated.push(token.token);
                sampled.push(token.clone());
                generated.len() < max
            })
            .expect("gerar com logprobs");
    } else {
        runtime
            .generate(&mut session, prompt, &config, |token| {
                generated.push(token);
                generated.len() < max
            })
            .expect("gerar");
    }
    assert_eq!(generated.len(), max);
    (generated, sampled)
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1)"]
fn mtp_greedy_concorda_com_geracao_normal_e_logprobs() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let runtime = Runtime::from_gguf_set_with_threads(&set, 4).expect("runtime");
    let prompt = [1u32, 2, 3, 4];
    let max = 16;

    set_mtp(false);
    let (normal, normal_logprobs) = run(&runtime, &prompt, max, false);
    let (normal_lp, _) = run(&runtime, &prompt, max, true);
    assert_eq!(normal, normal_lp);
    let _ = normal_logprobs;

    set_mtp(true);
    let (mtp, _) = run(&runtime, &prompt, max, false);
    let (mtp_lp, sampled) = run(&runtime, &prompt, max, true);
    set_mtp(false);
    assert_eq!(normal, mtp, "caminho MTP divergiu do greedy normal");
    assert_eq!(normal, mtp_lp, "caminho MTP com logprobs divergiu");
    assert_eq!(sampled.len(), max);
    for token in &sampled {
        assert!(token.logprob.is_finite());
        assert!(
            token
                .top_logprobs
                .iter()
                .all(|(_, value)| value.is_finite()),
            "logprob não finito"
        );
        assert!(
            token
                .top_logprobs
                .first()
                .is_none_or(|(id, _)| *id == token.token),
            "top_logprobs não começa pelo token escolhido"
        );
    }
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1), LOBSTER_QWEN4_MTP_FILE e a GPU Vulkan"]
fn mtp_hibrido_vulkan_arquivo_separado_concorda_com_geracao_normal() {
    let mtp_path =
        std::env::var_os("LOBSTER_QWEN4_MTP_FILE").expect("informe LOBSTER_QWEN4_MTP_FILE");
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let mtp_set = GgufSet::open(mtp_path).expect("abrir arquivo MTP separado");
    let runtime =
        Runtime::from_gguf_set_with_backend_and_mtp(&set, BackendKind::Vulkan, 4, Some(&mtp_set))
            .expect("runtime com MTP separado");
    let prompt = [1u32, 2, 3, 4];
    let max = 16;

    set_mtp(false);
    let (normal, _) = run(&runtime, &prompt, max, false);

    set_mtp(true);
    let (mtp, sampled_run) = run(&runtime, &prompt, max, true);
    set_mtp(false);
    assert_eq!(
        normal, mtp,
        "MTP de arquivo separado divergiu do greedy normal"
    );
    assert_eq!(sampled_run.len(), max);
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1) e a GPU Vulkan"]
fn mtp_hibrido_vulkan_concorda_com_geracao_normal() {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    let runtime =
        Runtime::from_gguf_set_with_backend(&set, BackendKind::Vulkan, 4).expect("runtime");
    let prompt = [1u32, 2, 3, 4];
    let max = 16;

    set_mtp(false);
    let (normal, _) = run(&runtime, &prompt, max, false);
    let (normal_lp, _) = run(&runtime, &prompt, max, true);
    assert_eq!(normal, normal_lp);

    set_mtp(true);
    let (mtp, _) = run(&runtime, &prompt, max, false);
    let (mtp_lp, sampled) = run(&runtime, &prompt, max, true);
    set_mtp(false);
    assert_eq!(normal, mtp, "MTP híbrido divergiu do greedy normal");
    assert_eq!(normal, mtp_lp, "MTP híbrido com logprobs divergiu");
    assert_eq!(sampled.len(), max);
}
