//! Testes do fallback do encoder visual para o CPU.

use lobster_core_cpu::CpuBackend;
use lobster_llm_vision::VisionError;

use super::with_gpu_fallback;
use crate::error::RuntimeError;

#[test]
fn encoder_cai_para_cpu_e_avisa_quando_gpu_falha() {
    let gpu = CpuBackend::default();
    let mut gpu_called = false;
    let mut cpu_called = false;
    let mut warning = String::new();
    let result: Result<u32, RuntimeError> = with_gpu_fallback(
        Some(&gpu),
        |_| {
            gpu_called = true;
            Err(VisionError::Invalid("falha simulada".into()).into())
        },
        || {
            cpu_called = true;
            Ok(7)
        },
        |err| warning = format!("aviso: encoder visual falhou na GPU ({err}); usando CPU"),
    );
    assert_eq!(result.expect("fallback deve usar CPU"), 7);
    assert!(gpu_called, "o backend GPU deveria ter sido tentado");
    assert!(cpu_called, "o backend CPU deveria ter sido usado");
    assert!(warning.contains("aviso: encoder visual falhou na GPU"));
    assert!(warning.contains("falha simulada"));
    assert!(warning.contains("usando CPU"));
}

#[test]
fn encoder_sem_gpu_usa_cpu_sem_aviso() {
    let mut warned = false;
    let result: Result<u32, RuntimeError> = with_gpu_fallback(
        None,
        |_| panic!("não deve usar GPU"),
        || Ok(11),
        |_| warned = true,
    );
    assert_eq!(result.expect("CPU direto"), 11);
    assert!(!warned, "não deve avisar quando não há GPU");
}

#[test]
fn encoder_com_gpu_ok_nao_usa_cpu_nem_avisa() {
    let gpu = CpuBackend::default();
    let mut cpu_called = false;
    let mut warned = false;
    let result: Result<u32, RuntimeError> = with_gpu_fallback(
        Some(&gpu),
        |_| Ok(3),
        || {
            cpu_called = true;
            Ok(4)
        },
        |_| warned = true,
    );
    assert_eq!(result.expect("GPU ok"), 3);
    assert!(!cpu_called);
    assert!(!warned);
}

#[test]
fn encoder_propaga_erro_do_cpu_no_fallback() {
    let gpu = CpuBackend::default();
    let mut warned = false;
    let result: Result<u32, RuntimeError> = with_gpu_fallback(
        Some(&gpu),
        |_| Err(VisionError::Invalid("sem GPU".into()).into()),
        || Err(VisionError::Invalid("CPU falhou".into()).into()),
        |_| warned = true,
    );
    assert!(result.is_err());
    assert!(
        warned,
        "o aviso da GPU deve ser emitido antes do erro do CPU"
    );
}
