//! Testes de seleção explícita de backend no runtime.
//!
//! Backends GPU são testados de verdade quando há adaptador; sem adaptador o
//! teste imprime que foi ignorado e retorna, sem esconder outros erros de
//! inicialização ou execução.

mod common;

use common::{tiny_gguf, write_temp};
use lobster_core_backend::BackendError;
use lobster_llm_runtime::{BackendKind, Runtime, RuntimeError};

fn parse(raw: &str) -> BackendKind {
    raw.parse().expect("backend válido")
}

#[test]
fn nomes_de_backend_sao_aceitos_sem_diferenciar_caixa() {
    assert_eq!(parse("cpu"), BackendKind::Cpu);
    assert_eq!(parse("CPU"), BackendKind::Cpu);
    assert_eq!(parse("Vulkan"), BackendKind::Vulkan);
    assert_eq!(parse("WGPU"), BackendKind::Wgpu);
    assert_eq!(BackendKind::default(), BackendKind::Cpu);
    assert_eq!(BackendKind::Cpu.to_string(), "cpu");
    assert_eq!(BackendKind::Vulkan.as_str(), "vulkan");
    assert_eq!(BackendKind::Wgpu.as_str(), "wgpu");
    assert!(BackendKind::Cpu.uses_threads());
    assert!(!BackendKind::Vulkan.uses_threads());
    assert!(!BackendKind::Wgpu.uses_threads());
    assert!("metal".parse::<BackendKind>().is_err());
    assert!("".parse::<BackendKind>().is_err());
}

#[test]
fn runtime_cpu_e_padrao_e_informa_backend() {
    let bytes = tiny_gguf();
    let file = write_temp(&bytes);
    let runtime = Runtime::open(file.path()).expect("abrir cpu");
    assert_eq!(runtime.backend_kind(), BackendKind::Cpu);

    let mut session = runtime.new_session(4).expect("sessão");
    runtime.forward(&mut session, &[0, 1]).expect("forward cpu");
    assert!(
        session
            .logits_values()
            .iter()
            .all(|value| value.is_finite())
    );
}

/// Executa o mesmo modelo em CPU e na GPU; sem adaptador, ignora o teste.
fn compare_gpu_backend(kind: BackendKind) {
    let bytes = tiny_gguf();
    let file = write_temp(&bytes);
    let cpu = Runtime::open(file.path()).expect("cpu");
    let gpu = match Runtime::open_with_backend(file.path(), kind, 1) {
        Ok(runtime) => runtime,
        Err(RuntimeError::Backend(BackendError::ExecutionFailed { detail, .. }))
            if detail.to_ascii_lowercase().contains("indispon") =>
        {
            eprintln!("teste ignorado: backend {kind} indisponível ({detail})");
            return;
        }
        Err(err) => panic!("falha ao inicializar {kind}: {err}"),
    };
    assert_eq!(gpu.backend_kind(), kind);

    let mut cpu_session = cpu.new_session(4).expect("sessão cpu");
    let mut gpu_session = gpu.new_session(4).expect("sessão gpu");
    cpu.forward(&mut cpu_session, &[0, 1, 2])
        .expect("forward cpu");
    gpu.forward(&mut gpu_session, &[0, 1, 2])
        .expect("forward gpu");
    assert_logits_close(kind, &gpu_session, &cpu_session);

    // Caminho incremental (decode): um token por vez usando o cache anterior.
    cpu.forward(&mut cpu_session, &[3]).expect("decode cpu");
    gpu.forward(&mut gpu_session, &[3]).expect("decode gpu");
    assert_logits_close(kind, &gpu_session, &cpu_session);

    // Recomeça do zero para exercitar o reset do cache e o prompt de 1 token.
    cpu_session.reset();
    gpu_session.reset();
    cpu.forward(&mut cpu_session, &[2])
        .expect("prompt único cpu");
    gpu.forward(&mut gpu_session, &[2])
        .expect("prompt único gpu");
    assert_logits_close(kind, &gpu_session, &cpu_session);
}

/// Compara os logits da sessão GPU com a referência CPU dentro da tolerância.
fn assert_logits_close(
    kind: BackendKind,
    actual_session: &lobster_llm_runtime::Session,
    expected_session: &lobster_llm_runtime::Session,
) {
    let expected = expected_session.logits_values();
    let actual = actual_session.logits_values();
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 1e-3 * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= tolerance,
            "logit {index}: {kind} obteve {a}, cpu esperava {e}"
        );
    }
}

#[test]
fn runtime_vulkan_bate_com_cpu_ou_ignora() {
    compare_gpu_backend(BackendKind::Vulkan);
}

#[test]
fn runtime_wgpu_bate_com_cpu_ou_ignora() {
    compare_gpu_backend(BackendKind::Wgpu);
}
