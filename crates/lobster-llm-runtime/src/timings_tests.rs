//! Testes das métricas de tempo e taxa de geração.

use std::time::Duration;

use super::{GenerationTimer, GenerationTimings};

#[test]
fn taxas_de_prompt_e_decode() {
    let timings = GenerationTimings::from_durations(
        10,
        Duration::from_millis(500),
        11,
        Duration::from_millis(250),
    );
    assert_eq!(timings.prompt_tokens, 10);
    assert_eq!(timings.predicted_tokens, 11);
    assert!((timings.prompt_ms - 500.0).abs() < 1e-9);
    assert!((timings.predicted_ms - 250.0).abs() < 1e-9);
    assert!((timings.prompt_per_second() - 20.0).abs() < 1e-9);
    // 10 passos entre 11 tokens em 250 ms.
    assert!((timings.predicted_per_second() - 40.0).abs() < 1e-9);
}

#[test]
fn contagens_e_tempos_nulos_dao_taxa_zero() {
    let sem_prompt = GenerationTimings::from_durations(
        0,
        Duration::from_millis(100),
        2,
        Duration::from_millis(100),
    );
    assert_eq!(sem_prompt.prompt_per_second(), 0.0);

    let um_token =
        GenerationTimings::from_durations(5, Duration::from_millis(100), 1, Duration::ZERO);
    assert_eq!(um_token.predicted_per_second(), 0.0);

    let zero_tempo = GenerationTimings::from_durations(5, Duration::ZERO, 5, Duration::ZERO);
    assert_eq!(zero_tempo.prompt_per_second(), 0.0);
    assert_eq!(zero_tempo.predicted_per_second(), 0.0);
}

#[test]
fn timer_conta_tokens_emitidos() {
    let mut timer = GenerationTimer::start();
    timer.on_token();
    timer.on_token();
    timer.on_token();
    let timings = timer.finish(4, 3);
    assert_eq!(timings.prompt_tokens, 4);
    assert_eq!(timings.predicted_tokens, 3);
    assert!(timings.prompt_ms >= 0.0);
    assert!(timings.predicted_ms >= 0.0);
    assert!(timings.prompt_ms.is_finite());
    assert!(timings.predicted_ms.is_finite());
}

#[test]
fn timer_sem_tokens_nao_panica() {
    let timings = GenerationTimer::start().finish(2, 0);
    assert_eq!(timings.prompt_tokens, 2);
    assert_eq!(timings.predicted_tokens, 0);
    assert_eq!(timings.predicted_ms, 0.0);
    assert_eq!(timings.predicted_per_second(), 0.0);
}
