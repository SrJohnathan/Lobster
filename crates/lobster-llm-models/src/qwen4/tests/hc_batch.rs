//! Testes do mix e do combine das hyper-connections em lote (prefill).
//!
//! Cada linha do lote precisa reproduzir exatamente o caminho por token nas
//! três formas de injeção (combinada, separada e cabeça sem injeção).

use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;
use crate::qwen4::hc::{HcBatchScratch, HcInject, HcMixer, combine_batch};

const N_EMBD: usize = 8;
const HC: usize = 3;
const LOW_RANK: usize = 4;
const EPSILON: f32 = 1e-5;
const BATCH: usize = 3;

// Valores pseudoaleatórios determinísticos no intervalo `[-scale, scale]`.
fn pseudo_values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

// Tensor F32 row-major com as dimensões informadas.
fn tensor(values: &[f32], rows: usize, cols: usize) -> Tensor {
    Tensor::from_f32(Shape::new(vec![rows, cols]), values.to_vec()).expect("tensor F32")
}

// Conjunto de pesos e os três mixers que compartilham a mesma base.
struct Mixers {
    combined: HcMixer,
    separate: HcMixer,
    head: HcMixer,
}

// Gera os pesos e monta os mixers combinado, separado e cabeça.
fn mixers() -> Mixers {
    let hc_dim = HC * N_EMBD;
    let norm: Vec<f32> = pseudo_values(1, hc_dim, 0.5)
        .into_iter()
        .map(|value| 1.0 + value)
        .collect();
    let down_inject = pseudo_values(2, (LOW_RANK + HC) * hc_dim, 0.2);
    let up = pseudo_values(3, hc_dim * LOW_RANK, 0.2);
    let down: Vec<f32> = down_inject[..LOW_RANK * hc_dim].to_vec();
    let inject_rows: Vec<f32> = down_inject[LOW_RANK * hc_dim..].to_vec();
    let build = |down_values: &[f32], rows: usize, inject: HcInject| {
        HcMixer::new(
            N_EMBD,
            HC,
            LOW_RANK,
            EPSILON,
            norm.clone(),
            tensor(down_values, rows, hc_dim),
            inject,
            tensor(&up, hc_dim, LOW_RANK),
        )
        .expect("mixer HC válido")
    };
    Mixers {
        combined: build(&down_inject, LOW_RANK + HC, HcInject::Combined),
        separate: build(
            &down,
            LOW_RANK,
            HcInject::Separate(tensor(&inject_rows, HC, hc_dim)),
        ),
        head: build(&down, LOW_RANK, HcInject::Absent),
    }
}

// Lote de residuais `[BATCH, HC * N_EMBD]`.
fn residual_batch(seed: u64) -> Vec<f32> {
    pseudo_values(seed, BATCH * HC * N_EMBD, 1.0)
}

// Confere o lote contra o caminho por token, linha a linha.
fn assert_matches_sequential(mixer: &HcMixer, residual: &[f32], with_inject: bool) {
    let hc_dim = HC * N_EMBD;
    let backend = CpuBackend::default();
    let mut single = mixer.scratch().expect("workspace HC");
    let mut batch_scratch = HcBatchScratch::new(N_EMBD, HC, LOW_RANK, BATCH).expect("lote HC");
    let mut expected_mixed = vec![0.0f32; BATCH * N_EMBD];
    let mut expected_inject = vec![0.0f32; BATCH * HC];
    for token in 0..BATCH {
        let row = &residual[token * hc_dim..(token + 1) * hc_dim];
        let out = &mut expected_mixed[token * N_EMBD..(token + 1) * N_EMBD];
        let inject = with_inject.then(|| &mut expected_inject[token * HC..(token + 1) * HC]);
        mixer
            .mix(&backend, row, out, inject, &mut single)
            .expect("mix por token");
    }
    let residual_tensor = tensor(residual, BATCH, hc_dim);
    let mut mixed = tensor(&[0.0f32; BATCH * N_EMBD], BATCH, N_EMBD);
    let mut inject = tensor(&[0.0f32; BATCH * HC], BATCH, HC);
    let inject_arg = with_inject.then_some(&mut inject);
    mixer
        .mix_batch(
            &backend,
            &residual_tensor,
            &mut mixed,
            inject_arg,
            &mut batch_scratch,
        )
        .expect("mix em lote");
    let mixed_data = mixed.as_f32().expect("saída F32");
    for (actual, expected) in mixed_data.iter().zip(&expected_mixed) {
        assert!(
            (actual - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
            "mixed: {actual} vs {expected}"
        );
    }
    if with_inject {
        let inject_data = inject.as_f32().expect("injeção F32");
        for (actual, expected) in inject_data.iter().zip(&expected_inject) {
            assert!(
                (actual - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                "inject: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn mix_em_lote_bate_com_o_por_token_nas_tres_injecoes() {
    let mixers = mixers();
    let residual = residual_batch(4);
    assert_matches_sequential(&mixers.combined, &residual, true);
    assert_matches_sequential(&mixers.separate, &residual, true);
    assert_matches_sequential(&mixers.head, &residual, false);
}

#[test]
fn combine_em_lote_bate_com_o_por_token() {
    let hc_dim = HC * N_EMBD;
    let initial = residual_batch(5);
    let block = pseudo_values(6, BATCH * N_EMBD, 1.0);
    let inject = pseudo_values(7, BATCH * HC, 2.0);
    let mut expected = initial.clone();
    for token in 0..BATCH {
        crate::qwen4::hc::combine(
            &mut expected[token * hc_dim..(token + 1) * hc_dim],
            &block[token * N_EMBD..(token + 1) * N_EMBD],
            &inject[token * HC..(token + 1) * HC],
            N_EMBD,
        )
        .expect("combine por token");
    }
    let mut residual = tensor(&initial, BATCH, hc_dim);
    let block_tensor = tensor(&block, BATCH, N_EMBD);
    let inject_tensor = tensor(&inject, BATCH, HC);
    combine_batch(&mut residual, &block_tensor, &inject_tensor, N_EMBD).expect("combine em lote");
    let actual = residual.as_f32().expect("residual F32");
    for (actual, expected) in actual.iter().zip(&expected) {
        assert!((actual - expected).abs() <= 1e-6 * (1.0 + expected.abs()));
    }
}

#[test]
fn lote_rejeita_forma_incompativel_e_workspace_de_outro_tamanho() {
    let mixers = mixers();
    let backend = CpuBackend::default();
    const HC_DIM: usize = HC * N_EMBD;
    let residual = residual_batch(8);
    let mut scratch = HcBatchScratch::new(N_EMBD, HC, LOW_RANK, BATCH).expect("lote HC");
    let residual_tensor = tensor(&residual, BATCH, HC_DIM);
    let mut wrong_mixed = tensor(&[0.0f32; (BATCH - 1) * N_EMBD], BATCH - 1, N_EMBD);
    assert!(matches!(
        mixers.combined.mix_batch(
            &backend,
            &residual_tensor,
            &mut wrong_mixed,
            None,
            &mut scratch
        ),
        Err(ModelError::InvalidConfig(_))
    ));
    // Cabeça sem injeção não aceita buffer de injeção.
    let mut mixed = tensor(&[0.0f32; BATCH * N_EMBD], BATCH, N_EMBD);
    let mut inject = tensor(&[0.0f32; BATCH * HC], BATCH, HC);
    assert!(matches!(
        mixers.head.mix_batch(
            &backend,
            &residual_tensor,
            &mut mixed,
            Some(&mut inject),
            &mut scratch
        ),
        Err(ModelError::InvalidConfig(_))
    ));
    // Workspace de outro tamanho de lote é recusado.
    let mut small = HcBatchScratch::new(N_EMBD, HC, LOW_RANK, BATCH - 1).expect("lote menor");
    assert!(matches!(
        mixers
            .head
            .mix_batch(&backend, &residual_tensor, &mut mixed, None, &mut small),
        Err(ModelError::InvalidConfig(_))
    ));
    // Combine rejeita residual com forma errada.
    let block = tensor(&[0.0f32; BATCH * N_EMBD], BATCH, N_EMBD);
    let mut bad_residual = tensor(&[0.0f32; BATCH * HC_DIM], BATCH, HC_DIM);
    let bad_inject = tensor(&[0.0f32; BATCH * (HC - 1)], BATCH, HC - 1);
    assert!(matches!(
        combine_batch(&mut bad_residual, &block, &bad_inject, N_EMBD),
        Err(ModelError::InvalidConfig(_))
    ));
}
