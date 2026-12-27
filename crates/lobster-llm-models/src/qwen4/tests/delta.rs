//! Testes da camada delta net e do cache contra a referência escalar.

use lobster_core_cpu::CpuBackend;

use super::delta_ref::{
    CHANNELS, CONV_KERNEL, DeltaRefWeights, N_EMBD, VALUE_DIM, build_layer, matrix, pseudo_values,
    reference_step, test_config, weights,
};
use crate::ModelError;
use crate::qwen4::Qwen4Cache;
use crate::qwen4::delta_net::{BetaAlphaWeights, DeltaNetLayer, QkvzWeights};

// Compara dois vetores com tolerância relativa e absoluta.
fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: tamanho");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "{label}[{index}]: {a} vs {e} (diferença {})",
            (a - e).abs()
        );
    }
}

// Lote com os valores achatados em um único vetor F32.
fn flatten(inputs: &[Vec<f32>]) -> Vec<f32> {
    inputs.iter().flatten().copied().collect()
}

#[test]
fn camada_delta_net_bate_com_referencia_escalar() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let mut cache = Qwen4Cache::new(&config, 16).expect("cache");
    let inputs: Vec<Vec<f32>> = (0..7)
        .map(|t| pseudo_values(100 + t as u64, N_EMBD, 0.6))
        .collect();
    for position in 0..inputs.len() {
        let actual = layer
            .forward_token(&backend, &inputs[position], &mut cache)
            .expect("forward delta net");
        let expected = reference_step(&w, &inputs[..=position]);
        assert_close(&actual, &expected, 2e-4, "delta net");
        cache.advance().expect("avançar cache");
    }
    assert_eq!(cache.len(), inputs.len());
}

#[test]
fn lote_e_decode_incremental_produzem_a_mesma_saida() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let inputs: Vec<Vec<f32>> = (0..7)
        .map(|t| pseudo_values(200 + t as u64, N_EMBD, 0.6))
        .collect();
    let mut sequential = Qwen4Cache::new(&config, 16).expect("cache");
    let mut expected = Vec::new();
    for input in &inputs {
        expected.extend(
            layer
                .forward_token(&backend, input, &mut sequential)
                .expect("decode incremental"),
        );
        sequential.advance().expect("avançar");
    }

    // Lote único a partir do zero.
    let mut batch_cache = Qwen4Cache::new(&config, 16).expect("cache em lote");
    let batch = layer
        .forward_batch(&backend, &flatten(&inputs), &mut batch_cache)
        .expect("lote completo");
    assert_close(&batch, &expected, 1e-5, "lote completo");
    assert_eq!(batch_cache.len(), 0);
    batch_cache.advance_by(inputs.len()).expect("avançar lote");

    // Lotes parciais: estado e histórico da conv persistem entre chamadas.
    let mut chunk_cache = Qwen4Cache::new(&config, 16).expect("cache em partes");
    let first = layer
        .forward_batch(&backend, &flatten(&inputs[..3]), &mut chunk_cache)
        .expect("primeiro lote");
    assert_eq!(chunk_cache.len(), 0);
    chunk_cache.advance_by(3).expect("avançar 3");
    let second = layer
        .forward_batch(&backend, &flatten(&inputs[3..]), &mut chunk_cache)
        .expect("segundo lote");
    chunk_cache.advance_by(4).expect("avançar 4");
    assert_eq!(chunk_cache.len(), inputs.len());
    assert_close(&[first, second].concat(), &expected, 1e-5, "lotes parciais");
}

#[test]
fn reset_descarta_estado_e_historico() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let inputs: Vec<Vec<f32>> = (0..5)
        .map(|t| pseudo_values(300 + t as u64, N_EMBD, 0.6))
        .collect();
    let mut cache = Qwen4Cache::new(&config, 8).expect("cache");
    for input in &inputs {
        layer
            .forward_token(&backend, input, &mut cache)
            .expect("forward");
        cache.advance().expect("avançar");
    }
    cache.reset();
    assert!(cache.is_empty());
    let reused = layer
        .forward_token(&backend, &inputs[0], &mut cache)
        .expect("após reset");
    let expected = reference_step(&w, &inputs[..1]);
    assert_close(&reused, &expected, 2e-4, "após reset");
}

#[test]
fn delta_rejeita_entrada_cache_e_capacidade_invalidos() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let input = pseudo_values(400, N_EMBD, 0.5);
    let mut cache = Qwen4Cache::new(&config, 2).expect("cache");
    assert!(matches!(
        layer.forward_token(&backend, &input[..3], &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        layer.forward_batch(&backend, &input[..N_EMBD - 1], &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        layer.forward_batch(&backend, &[], &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    // Cache sem camadas lineares é incompatível com a camada delta net.
    let mut full_only = config.clone();
    full_only.recurrent = vec![false];
    let mut wrong = Qwen4Cache::new(&full_only, 4).expect("cache QSA");
    assert!(matches!(
        layer.forward_token(&backend, &input, &mut wrong),
        Err(ModelError::InvalidConfig(_))
    ));
    layer
        .forward_token(&backend, &input, &mut cache)
        .expect("primeiro token");
    cache.advance().expect("avançar");
    layer
        .forward_token(&backend, &input, &mut cache)
        .expect("segundo token");
    cache.advance().expect("avançar");
    assert!(matches!(
        cache.advance(),
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    assert!(matches!(
        layer.forward_token(&backend, &input, &mut cache),
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    let batch = flatten(&[input.clone(), input.clone()]);
    assert!(matches!(
        layer.forward_batch(&backend, &batch, &mut cache),
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    assert!(matches!(
        cache.advance_by(usize::MAX),
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    assert_eq!(cache.len(), 2);
}

#[test]
fn delta_rejeita_pesos_com_forma_invalida() {
    let config = test_config();
    let w: DeltaRefWeights = weights();
    let invalid = DeltaNetLayer::new(
        0,
        &config,
        QkvzWeights::Merged(matrix(&w.qkv_gate, CHANNELS + VALUE_DIM, N_EMBD)),
        BetaAlphaWeights::Merged(matrix(
            &w.beta_alpha,
            2 * super::delta_ref::N_V_HEADS,
            N_EMBD,
        )),
        w.conv[..CONV_KERNEL].to_vec(),
        w.dt,
        w.ssm_a,
        w.norm,
        matrix(&w.output, N_EMBD, VALUE_DIM),
    );
    assert!(matches!(invalid, Err(ModelError::InvalidConfig(_))));
}
