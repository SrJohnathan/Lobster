//! Testes da camada PLE e do cache contra a referência escalar.

use lobster_core_cpu::CpuBackend;

use super::ple_ref::{
    EOS, HC_DIM, HEAD_DIM, N_EMBD, NGRAM, PleRefWeights, TABLE_ROWS, build_layer, ple_config,
    pseudo_values, reference_rows, reference_step, tensor, test_config, weights,
};
use crate::ModelError;
use crate::qwen4::Qwen4Cache;
use crate::qwen4::ple::PleLayer;
use crate::qwen4::ple::hash::{ngram_rows, push_token};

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

// Sequência determinística de ids abaixo do vocabulário.
fn tokens(count: usize, seed: u64) -> Vec<u32> {
    pseudo_values(seed, count, 1.0)
        .into_iter()
        .map(|value| 2 + (value.abs() * 4.0) as u32 % 6)
        .collect()
}

#[test]
fn camada_ple_bate_com_referencia_escalar() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let ids = tokens(6, 71);
    let hidden: Vec<Vec<f32>> = (0..ids.len())
        .map(|step| pseudo_values(500 + step as u64, HC_DIM, 0.4))
        .collect();
    let mut cache = Qwen4Cache::new(&config, 16).expect("cache");
    for index in 0..ids.len() {
        let actual = layer
            .forward_token(&backend, &hidden[index], ids[index], &mut cache)
            .expect("forward PLE");
        let expected = reference_step(&w, &hidden[..=index], &ids[..=index]);
        assert_close(&actual, &expected, 2e-4, "PLE");
        cache.advance().expect("avançar cache");
    }
    assert_eq!(cache.len(), ids.len());
}

#[test]
fn hash_do_ple_reinicia_no_eos_e_no_inicio() {
    let config = test_config();
    let ple = ple_config();
    // `[5, 5, EOS, 7, 5]`: o EOS corta a janela dele e dos anteriores.
    let ids = [5u32, 5, EOS, 7, 5];
    let mut prev = vec![None; NGRAM - 1];
    for (index, &token) in ids.iter().enumerate() {
        let mut rows = vec![0u32; ple.n_heads];
        ngram_rows(token, &prev, &ple, &mut rows).expect("hash PLE");
        assert_eq!(
            rows,
            reference_rows(&ids, index),
            "linhas na posição {index}"
        );
        push_token(&mut prev, token, NGRAM - 1);
    }
    assert_eq!(prev, vec![Some(7), Some(5)]);
    // Vocabulário por cabeça inválido (vazio) é rejeitado.
    let mut broken = ple.clone();
    broken.head_vocab_sizes[0] = 0;
    let mut rows = vec![0u32; broken.n_heads];
    assert!(ngram_rows(5, &[None, None], &broken, &mut rows).is_err());
    // Janela com comprimento errado também.
    assert!(ngram_rows(5, &[None], &ple, &mut rows).is_err());
    assert!(config.ple.is_some());
}

#[test]
fn lote_e_decode_incremental_produzem_a_mesma_saida() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let ids = tokens(5, 91);
    let hidden: Vec<Vec<f32>> = (0..ids.len())
        .map(|step| pseudo_values(600 + step as u64, HC_DIM, 0.4))
        .collect();
    let flat: Vec<f32> = hidden.iter().flatten().copied().collect();

    let mut sequential = Qwen4Cache::new(&config, 16).expect("cache");
    let mut expected = Vec::new();
    for (index, input) in hidden.iter().enumerate() {
        expected.extend(
            layer
                .forward_token(&backend, input, ids[index], &mut sequential)
                .expect("decode incremental"),
        );
        sequential.advance().expect("avançar");
    }

    let mut batch_cache = Qwen4Cache::new(&config, 16).expect("cache em lote");
    let batch = layer
        .forward_batch(&backend, &flat, &ids, &mut batch_cache)
        .expect("lote completo");
    assert_close(&batch, &expected, 1e-5, "lote completo");
    assert_eq!(batch_cache.len(), 0);

    // Lotes parciais preservam histórico da conv e janela de tokens.
    let mut chunk_cache = Qwen4Cache::new(&config, 16).expect("cache em partes");
    let first = layer
        .forward_batch(&backend, &flat[..2 * HC_DIM], &ids[..2], &mut chunk_cache)
        .expect("primeiro lote");
    chunk_cache.advance_by(2).expect("avançar 2");
    let second = layer
        .forward_batch(&backend, &flat[2 * HC_DIM..], &ids[2..], &mut chunk_cache)
        .expect("segundo lote");
    chunk_cache.advance_by(3).expect("avançar 3");
    assert_eq!(chunk_cache.len(), ids.len());
    assert_close(&[first, second].concat(), &expected, 1e-5, "lotes parciais");

    // Reset descarta histórico e janela de tokens.
    chunk_cache.reset();
    assert!(chunk_cache.is_empty());
    let reused = layer
        .forward_token(&backend, &hidden[0], ids[0], &mut chunk_cache)
        .expect("após reset");
    assert_close(&reused, &expected[..HC_DIM], 1e-5, "após reset");
}

#[test]
fn ple_rejeita_entrada_cache_e_capacidade_invalidos() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let backend = CpuBackend::default();
    let hidden = pseudo_values(700, HC_DIM, 0.3);
    let mut cache = Qwen4Cache::new(&config, 1).expect("cache");
    assert!(matches!(
        layer.forward_token(&backend, &hidden[..HC_DIM - 1], 3, &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        layer.forward_batch(&backend, &hidden, &[3, 4], &mut cache),
        Err(ModelError::InvalidConfig(_))
    ));
    // Cache de modelo sem PLE é incompatível com a camada.
    let mut without = config.clone();
    without.ple = None;
    let mut wrong = Qwen4Cache::new(&without, 4).expect("cache sem PLE");
    assert!(
        layer
            .forward_token(&backend, &hidden, 3, &mut wrong)
            .is_err()
    );
    layer
        .forward_token(&backend, &hidden, 3, &mut cache)
        .expect("primeiro token");
    cache.advance().expect("avançar");
    assert!(matches!(
        cache.advance(),
        Err(ModelError::ContextLengthExceeded { capacity: 1 })
    ));
    assert!(matches!(
        layer.forward_token(&backend, &hidden, 3, &mut cache),
        Err(ModelError::ContextLengthExceeded { capacity: 1 })
    ));
}

#[test]
fn ple_rejeita_pesos_e_camada_invalidos() {
    let config = test_config();
    let w: PleRefWeights = weights();
    // Kernel da conv com tamanho errado.
    let invalid = PleLayer::new(
        0,
        &config,
        ple_config(),
        tensor(&w.table, &[TABLE_ROWS, HEAD_DIM]),
        tensor(&w.key, &[HC_DIM, N_EMBD]),
        tensor(&w.value, &[N_EMBD, N_EMBD]),
        w.norm_key.clone(),
        w.norm_query.clone(),
        w.norm_conv.clone(),
        w.conv1d[..3].to_vec(),
    );
    assert!(matches!(invalid, Err(ModelError::InvalidConfig(_))));
    // Camada diferente da declarada.
    let wrong_layer = PleLayer::new(
        1,
        &config,
        ple_config(),
        tensor(&w.table, &[TABLE_ROWS, HEAD_DIM]),
        tensor(&w.key, &[HC_DIM, N_EMBD]),
        tensor(&w.value, &[N_EMBD, N_EMBD]),
        w.norm_key.clone(),
        w.norm_query.clone(),
        w.norm_conv.clone(),
        w.conv1d.clone(),
    );
    assert!(matches!(wrong_layer, Err(ModelError::InvalidConfig(_))));
}
