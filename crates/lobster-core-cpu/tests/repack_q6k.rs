//! Testes do repack Q6_K 8×8 integrado ao backend CPU.

use lobster_core_backend::Backend;
use lobster_core_cpu::{CpuBackend, RepackStatus};
use lobster_core_quant::q6_k;
use lobster_core_tensor::{DType, Shape, Tensor};

/// Valores pseudoaleatórios determinísticos em `[-0.5, 0.5]`.
fn values(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * 0.5
        })
        .collect()
}

/// Cria um peso Q6_K `[rows, cols]` quantizando cada linha.
fn q6_k_weight(seed: u64, rows: usize, cols: usize) -> Tensor {
    let raw = values(seed, rows * cols);
    let blocks = cols / q6_k::BLOCK_VALUES;
    let row_bytes = blocks * q6_k::BLOCK_BYTES;
    let mut bytes = vec![0u8; rows * row_bytes];
    for row in 0..rows {
        let start = row * cols;
        let out_start = row * row_bytes;
        q6_k::quantize_row(
            &raw[start..start + cols],
            &mut bytes[out_start..out_start + row_bytes],
        )
        .expect("quantizar Q6_K");
    }
    Tensor::from_quantized(DType::Q6_K, Shape::new(vec![rows, cols]), bytes).expect("peso")
}

/// Indica se o repack 8×8 pode atuar neste processo.
fn repack_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "saída {index}: obtido {a}, esperado {e} (tolerância {limit})"
        );
    }
}

/// Bloco repackado Q6_K: 16 (d) + 128 (escalas) + 2048 (quants) + 32 (correção).
fn repacked_bytes(rows: usize, cols: usize) -> usize {
    rows / 8 * (cols / q6_k::BLOCK_VALUES) * 2224
}

#[test]
fn mat_mul_q6_k_usa_repack_e_concorda_com_bruto() {
    let backend = CpuBackend::default();
    let raw_backend = CpuBackend::with_repack_limit(1, 0).expect("backend sem repack");
    let (rows, cols, batch) = (24, 512, 6);
    let weight = q6_k_weight(0x8101, rows, cols);
    let input_data = values(0x8202, batch * cols);
    let input =
        Tensor::from_f32(Shape::new(vec![batch, cols]), input_data.clone()).expect("entrada");
    let mut batch_out = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    backend
        .mat_mul(&weight, &input, &mut batch_out)
        .expect("mat_mul");
    let mut raw_out = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída bruta");
    raw_backend
        .mat_mul(&weight, &input, &mut raw_out)
        .expect("mat_mul bruto");
    let out = batch_out.as_f32().expect("F32").to_vec();
    let expected = raw_out.as_f32().expect("F32").to_vec();
    assert_close(&out, &expected, 1e-4);
    for t in 0..batch {
        let row_input = Tensor::from_f32(
            Shape::new(vec![cols]),
            input_data[t * cols..(t + 1) * cols].to_vec(),
        )
        .expect("entrada por token");
        let mut single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        backend
            .mat_vec(&weight, &row_input, &mut single)
            .expect("mat_vec");
        let mut raw_single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída bruta");
        raw_backend
            .mat_vec(&weight, &row_input, &mut raw_single)
            .expect("mat_vec bruto");
        assert_close(
            &out[t * rows..(t + 1) * rows],
            raw_single.as_f32().expect("F32"),
            1e-4,
        );
        assert_close(
            single.as_f32().expect("F32"),
            raw_single.as_f32().expect("F32"),
            1e-4,
        );
    }
    let stats = backend.repack_stats();
    if repack_available() {
        assert_eq!(stats.weights, 1);
        // 24/8 grupos × 512/256 blocos × bloco expandido de 2224 bytes = 6 × 2224.
        assert_eq!(stats.bytes, repacked_bytes(rows, cols));
    } else {
        assert_eq!(stats.weights, 0);
        assert_eq!(stats.bytes, 0);
    }
}

#[test]
fn mat_vec_q6_k_fica_no_kernel_bruto_sem_repack() {
    let backend = CpuBackend::default();
    let raw_backend = CpuBackend::with_repack_limit(1, 0).expect("backend sem repack");
    let (rows, cols) = (16, 512);
    let weight = q6_k_weight(0x8606, rows, cols);
    let input = Tensor::from_f32(Shape::new(vec![cols]), values(0x8707, cols)).expect("entrada");
    let mut out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    backend.mat_vec(&weight, &input, &mut out).expect("mat_vec");
    let mut raw_out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída bruta");
    raw_backend
        .mat_vec(&weight, &input, &mut raw_out)
        .expect("mat_vec bruto");
    assert_close(
        out.as_f32().expect("F32"),
        raw_out.as_f32().expect("F32"),
        1e-6,
    );
    // Decode não prepara o repack Q6_K; ele existe só para o GEMM do prefill.
    let stats = backend.repack_stats();
    assert_eq!(stats.weights, 0);
    assert_eq!(stats.bytes, 0);
}

#[test]
fn orcamento_unico_inclui_q6_k_e_respeita_limite() {
    if !repack_available() {
        return;
    }
    let weight = q6_k_weight(0x8303, 16, 256);
    let bytes = repacked_bytes(16, 256);
    let fits = CpuBackend::with_repack_limit(1, bytes).expect("backend");
    fits.preload_linear_weights(&[&weight]).expect("preload");
    let stats = fits.repack_stats();
    assert_eq!(stats.status, RepackStatus::Enabled);
    assert_eq!(stats.weights, 1);
    assert_eq!(stats.bytes, bytes);

    let tight = CpuBackend::with_repack_limit(1, bytes - 1).expect("backend apertado");
    tight.preload_linear_weights(&[&weight]).expect("preload");
    let stats = tight.repack_stats();
    assert_eq!(stats.status, RepackStatus::OverBudget);
    assert_eq!(stats.weights, 0);
    assert_eq!(stats.bytes, 0);
}

#[test]
fn linhas_nao_multiplas_de_oito_q6_k_ficam_sem_repack() {
    let backend = CpuBackend::default();
    let (rows, cols) = (12, 256);
    let weight = q6_k_weight(0x8404, rows, cols);
    let input = Tensor::from_f32(Shape::new(vec![cols]), values(0x8505, cols)).expect("entrada");
    let mut out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    backend.mat_vec(&weight, &input, &mut out).expect("mat_vec");
    assert!(
        out.as_f32()
            .expect("F32")
            .iter()
            .all(|value| value.is_finite())
    );
    let stats = backend.repack_stats();
    assert_eq!(stats.weights, 0);
    assert_eq!(stats.bytes, 0);
}
