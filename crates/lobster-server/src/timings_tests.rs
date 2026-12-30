//! Testes do objeto `timings` do SSE.

use std::time::Duration;

use lobster_llm_runtime::GenerationTimings;

use super::timings_json;

#[test]
fn timings_tem_contagens_tempos_e_taxas() {
    let timings = GenerationTimings::from_durations(
        10,
        Duration::from_millis(500),
        11,
        Duration::from_millis(250),
    );
    let value = timings_json(&timings);
    assert_eq!(value["prompt_n"], 10);
    assert_eq!(value["predicted_n"], 11);
    assert!((value["prompt_ms"].as_f64().expect("ms") - 500.0).abs() < 1e-9);
    assert!((value["predicted_ms"].as_f64().expect("ms") - 250.0).abs() < 1e-9);
    assert!((value["prompt_per_second"].as_f64().expect("taxa") - 20.0).abs() < 1e-9);
    assert!((value["predicted_per_second"].as_f64().expect("taxa") - 40.0).abs() < 1e-9);
}

#[test]
fn timings_com_um_token_nao_define_taxa_de_decode() {
    let timings =
        GenerationTimings::from_durations(4, Duration::from_millis(400), 1, Duration::ZERO);
    let value = timings_json(&timings);
    assert_eq!(value["predicted_n"], 1);
    assert_eq!(value["predicted_ms"], 0.0);
    assert_eq!(value["predicted_per_second"], 0.0);
    assert!((value["prompt_per_second"].as_f64().expect("taxa") - 10.0).abs() < 1e-9);
}
