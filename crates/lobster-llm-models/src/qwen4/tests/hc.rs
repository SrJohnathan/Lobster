//! Testes das hyper-connections contra uma referência escalar independente.

use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;
use crate::qwen4::hc::{HcInject, HcMixer, HcScratch, combine};

const N_EMBD: usize = 8;
const HC: usize = 3;
const LOW_RANK: usize = 4;
const EPSILON: f32 = 1e-5;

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

// Tensor F32 row-major `[rows, cols]` a partir dos valores.
fn matrix(values: &[f32], rows: usize, cols: usize) -> Tensor {
    Tensor::from_f32(Shape::new(vec![rows, cols]), values.to_vec()).expect("tensor F32")
}

// Produto matriz-vetor escalar com matriz row-major `[rows, cols]`.
fn matvec(weight: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|row| (0..cols).map(|col| weight[row * cols + col] * x[col]).sum())
        .collect()
}

// RMSNorm agrupada de referência: normaliza cada fluxo e aplica a gama.
fn rms_grouped(input: &[f32], weight: &[f32], n_embd: usize, epsilon: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    for (stream, chunk) in input.chunks_exact(n_embd).enumerate() {
        let mean = chunk.iter().map(|v| v * v).sum::<f32>() / n_embd as f32;
        let scale = (mean + epsilon).sqrt().recip();
        for (index, &value) in chunk.iter().enumerate() {
            let slot = stream * n_embd + index;
            out[slot] = value * scale * weight[slot];
        }
    }
    out
}

// Mix de referência com matriz combinada `[low_rank + hc, hc * n_embd]`.
fn mix_reference(
    norm: &[f32],
    down_inject: &[f32],
    up: &[f32],
    residual: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let hc_dim = HC * N_EMBD;
    let xn = rms_grouped(residual, norm, N_EMBD, EPSILON);
    let inv_hc = 1.0 / HC as f32;
    let raw = matvec(down_inject, LOW_RANK + HC, hc_dim, &xn);
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let lo: Vec<f32> = raw[..LOW_RANK].iter().map(|&v| silu(v * inv_hc)).collect();
    let inject: Vec<f32> = raw[LOW_RANK..LOW_RANK + HC]
        .iter()
        .map(|&v| v * inv_hc)
        .collect();
    let gate = matvec(up, hc_dim, LOW_RANK, &lo);
    let mut mixed = vec![0.0f32; N_EMBD];
    for (feature, slot) in mixed.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for stream in 0..HC {
            let index = stream * N_EMBD + feature;
            let sigmoid = 1.0 / (1.0 + (-gate[index]).exp());
            sum += xn[index] * sigmoid;
        }
        *slot = sum * inv_hc;
    }
    (mixed, inject)
}

// Monta os pesos comuns do teste: gama, matriz combinada e projeção up.
fn weights() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let hc_dim = HC * N_EMBD;
    let norm = pseudo_values(1, hc_dim, 0.5)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let down_inject = pseudo_values(2, (LOW_RANK + HC) * hc_dim, 0.2);
    let up = pseudo_values(3, hc_dim * LOW_RANK, 0.2);
    (norm, down_inject, up)
}

// Mixer combinado com os pesos gerados.
fn combined_mixer(norm: &[f32], down_inject: &[f32], up: &[f32]) -> HcMixer {
    let hc_dim = HC * N_EMBD;
    HcMixer::new(
        N_EMBD,
        HC,
        LOW_RANK,
        EPSILON,
        norm.to_vec(),
        matrix(down_inject, LOW_RANK + HC, hc_dim),
        HcInject::Combined,
        matrix(up, hc_dim, LOW_RANK),
    )
    .expect("mixer combinado válido")
}

#[test]
fn mix_combinado_bate_com_referencia() {
    let (norm, down_inject, up) = weights();
    let mixer = combined_mixer(&norm, &down_inject, &up);
    let residual = pseudo_values(4, HC * N_EMBD, 1.0);
    let (expected_mixed, expected_inject) = mix_reference(&norm, &down_inject, &up, &residual);
    let backend = CpuBackend::default();
    let mut scratch = mixer.scratch().expect("workspace HC");
    let mut mixed = vec![0.0f32; N_EMBD];
    let mut inject = vec![0.0f32; HC];
    mixer
        .mix(
            &backend,
            &residual,
            &mut mixed,
            Some(&mut inject),
            &mut scratch,
        )
        .expect("mix HC");
    for (actual, expected) in mixed.iter().zip(&expected_mixed) {
        assert!((actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()));
    }
    for (actual, expected) in inject.iter().zip(&expected_inject) {
        assert!((actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()));
    }
}

#[test]
fn mix_separado_e_cabeca_sem_injecao_equivalem_ao_combinado() {
    let (norm, down_inject, up) = weights();
    let hc_dim = HC * N_EMBD;
    let combined = combined_mixer(&norm, &down_inject, &up);
    let down: Vec<f32> = down_inject[..LOW_RANK * hc_dim].to_vec();
    let inject_rows: Vec<f32> = down_inject[LOW_RANK * hc_dim..].to_vec();
    let separate = HcMixer::new(
        N_EMBD,
        HC,
        LOW_RANK,
        EPSILON,
        norm.clone(),
        matrix(&down, LOW_RANK, hc_dim),
        HcInject::Separate(matrix(&inject_rows, HC, hc_dim)),
        matrix(&up, hc_dim, LOW_RANK),
    )
    .expect("mixer separado válido");
    let head = HcMixer::new(
        N_EMBD,
        HC,
        LOW_RANK,
        EPSILON,
        norm.clone(),
        matrix(&down, LOW_RANK, hc_dim),
        HcInject::Absent,
        matrix(&up, hc_dim, LOW_RANK),
    )
    .expect("cabeça HC válida");
    let residual = pseudo_values(5, HC * N_EMBD, 1.0);
    let backend = CpuBackend::default();
    let mut scratch = combined.scratch().expect("workspace HC");
    let mut mixed_combined = vec![0.0f32; N_EMBD];
    let mut inject_combined = vec![0.0f32; HC];
    combined
        .mix(
            &backend,
            &residual,
            &mut mixed_combined,
            Some(&mut inject_combined),
            &mut scratch,
        )
        .expect("mix combinado");
    let mut mixed_separate = vec![0.0f32; N_EMBD];
    let mut inject_separate = vec![0.0f32; HC];
    separate
        .mix(
            &backend,
            &residual,
            &mut mixed_separate,
            Some(&mut inject_separate),
            &mut scratch,
        )
        .expect("mix separado");
    let mut mixed_head = vec![0.0f32; N_EMBD];
    head.mix(&backend, &residual, &mut mixed_head, None, &mut scratch)
        .expect("mix da cabeça");
    for index in 0..N_EMBD {
        assert!((mixed_combined[index] - mixed_separate[index]).abs() < 1e-6);
        assert!((mixed_combined[index] - mixed_head[index]).abs() < 1e-6);
    }
    for index in 0..HC {
        assert!((inject_combined[index] - inject_separate[index]).abs() < 1e-6);
    }
}

#[test]
fn combine_usa_dois_sigmoide_da_injecao_por_fluxo() {
    let residual_initial = pseudo_values(6, HC * N_EMBD, 1.0);
    let block = pseudo_values(7, N_EMBD, 1.0);
    let inject = pseudo_values(8, HC, 2.0);
    let mut residual = residual_initial.clone();
    combine(&mut residual, &block, &inject, N_EMBD).expect("combine HC");
    for (stream, &value) in inject.iter().enumerate() {
        let weight = 2.0 / (1.0 + (-value).exp());
        for (feature, &out) in block.iter().enumerate() {
            let index = stream * N_EMBD + feature;
            let expected = residual_initial[index] + out * weight;
            assert!((residual[index] - expected).abs() <= 1e-5 * (1.0 + expected.abs()));
        }
    }
}

#[test]
fn mix_e_combine_rejeitam_dimensoes_e_injecao_invalidas() {
    let (norm, down_inject, up) = weights();
    let combined = combined_mixer(&norm, &down_inject, &up);
    let backend = CpuBackend::default();
    let residual = vec![0.0f32; HC * N_EMBD];
    let mut mixed = vec![0.0f32; N_EMBD];
    let mut inject = vec![0.0f32; HC];
    let mut scratch = combined.scratch().expect("workspace HC");
    assert!(matches!(
        combined.mix(
            &backend,
            &residual[..3],
            &mut mixed,
            Some(&mut inject),
            &mut scratch
        ),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        combined.mix(&backend, &residual, &mut mixed, None, &mut scratch),
        Err(ModelError::InvalidConfig(_))
    ));
    let mut small_scratch = HcScratch::new(N_EMBD, HC, LOW_RANK + 1).expect("workspace");
    assert!(matches!(
        combined.mix(
            &backend,
            &residual,
            &mut mixed,
            Some(&mut inject),
            &mut small_scratch
        ),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        combine(&mut residual.clone(), &mixed[..3], &inject, N_EMBD),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        combine(&mut residual.clone(), &mixed, &inject[..1], N_EMBD),
        Err(ModelError::InvalidConfig(_))
    ));
    // Cabeça sem injeção rejeita buffer de injeção.
    let down: Vec<f32> = down_inject[..LOW_RANK * HC * N_EMBD].to_vec();
    let head = HcMixer::new(
        N_EMBD,
        HC,
        LOW_RANK,
        EPSILON,
        norm.clone(),
        matrix(&down, LOW_RANK, HC * N_EMBD),
        HcInject::Absent,
        matrix(&up, HC * N_EMBD, LOW_RANK),
    )
    .expect("cabeça HC válida");
    assert!(matches!(
        head.mix(
            &backend,
            &residual,
            &mut mixed,
            Some(&mut inject),
            &mut scratch
        ),
        Err(ModelError::InvalidConfig(_))
    ));
    // Construtor rejeita gama errada e hc == 1.
    assert!(matches!(
        HcMixer::new(
            N_EMBD,
            HC,
            LOW_RANK,
            EPSILON,
            vec![1.0; HC * N_EMBD - 1],
            matrix(&down_inject, LOW_RANK + HC, HC * N_EMBD),
            HcInject::Combined,
            matrix(&up, HC * N_EMBD, LOW_RANK),
        ),
        Err(ModelError::InvalidConfig(_))
    ));
    assert!(matches!(
        HcMixer::new(
            N_EMBD,
            1,
            LOW_RANK,
            EPSILON,
            vec![1.0; N_EMBD],
            matrix(
                &down_inject[..(LOW_RANK + 1) * N_EMBD],
                LOW_RANK + 1,
                N_EMBD
            ),
            HcInject::Combined,
            matrix(&up[..N_EMBD * LOW_RANK], N_EMBD, LOW_RANK),
        ),
        Err(ModelError::InvalidConfig(_))
    ));
}
