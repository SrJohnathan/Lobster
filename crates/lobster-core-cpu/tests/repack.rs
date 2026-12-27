//! Testes do repack Q4_K 8×8 integrado ao backend CPU.
//!
//! O repack depende de AVX2+FMA; em CPUs sem esses recursos os testes cobrem
//! apenas o caminho original (sem repack), conferindo que as estatísticas
//! ficam zeradas.

use lobster_core_backend::Backend;
use lobster_core_cpu::{CpuBackend, RepackStatus};
use lobster_core_quant::q4_k;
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

/// Cria um peso Q4_K `[rows, cols]` quantizando cada linha.
fn q4_k_weight(seed: u64, rows: usize, cols: usize) -> Tensor {
    let raw = values(seed, rows * cols);
    let blocks = cols / q4_k::BLOCK_VALUES;
    let mut bytes = vec![0u8; rows * blocks * q4_k::BLOCK_BYTES];
    let row_bytes = blocks * q4_k::BLOCK_BYTES;
    for row in 0..rows {
        let start = row * cols;
        let out_start = row * row_bytes;
        q4_k::quantize_row(
            &raw[start..start + cols],
            &mut bytes[out_start..out_start + row_bytes],
        )
        .expect("quantizar Q4_K");
    }
    Tensor::from_quantized(DType::Q4_K, Shape::new(vec![rows, cols]), bytes).expect("peso")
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

#[test]
fn mat_vec_e_mat_mul_usam_repack_e_concordam() {
    let backend = CpuBackend::default();
    let (rows, cols, batch) = (24, 512, 6);
    let weight = q4_k_weight(0x7101, rows, cols);
    let input_data = values(0x7202, batch * cols);
    let input =
        Tensor::from_f32(Shape::new(vec![batch, cols]), input_data.clone()).expect("entrada");
    let mut batch_out = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    backend
        .mat_mul(&weight, &input, &mut batch_out)
        .expect("mat_mul");
    let out = batch_out.as_f32().expect("F32").to_vec();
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
        assert_close(
            &out[t * rows..(t + 1) * rows],
            single.as_f32().expect("F32"),
            1e-5,
        );
    }
    // Segunda chamada não repacka de novo nem duplica a cópia.
    backend
        .mat_mul(&weight, &input, &mut batch_out)
        .expect("mat_mul 2");
    let stats = backend.repack_stats();
    if repack_available() {
        assert_eq!(stats.weights, 1);
        assert_eq!(stats.bytes, rows * cols / 256 * 144);
    } else {
        assert_eq!(stats.weights, 0);
        assert_eq!(stats.bytes, 0);
    }
}

#[test]
fn linhas_nao_multiplas_de_oito_ficam_sem_repack() {
    let backend = CpuBackend::default();
    let (rows, cols) = (12, 512);
    let weight = q4_k_weight(0x7303, rows, cols);
    let input = Tensor::from_f32(Shape::new(vec![cols]), values(0x7404, cols)).expect("entrada");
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

#[test]
fn repack_paralelo_concorda_com_serial_e_conta_um_peso() {
    let serial = CpuBackend::default();
    let parallel = CpuBackend::with_threads(3).expect("pool");
    let (rows, cols, batch) = (64, 512, 5);
    let weight = q4_k_weight(0x7505, rows, cols);
    let input_data = values(0x7606, batch * cols);
    let input =
        Tensor::from_f32(Shape::new(vec![batch, cols]), input_data.clone()).expect("entrada");
    let mut out_serial = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    let mut out_parallel = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    serial
        .mat_mul(&weight, &input, &mut out_serial)
        .expect("mat_mul serial");
    parallel
        .mat_mul(&weight, &input, &mut out_parallel)
        .expect("mat_mul paralelo");
    assert_close(
        out_parallel.as_f32().expect("F32"),
        out_serial.as_f32().expect("F32"),
        1e-6,
    );
    assert_eq!(parallel.repack_stats().weights, 1);
}

#[test]
fn preload_linear_prepara_pesos_e_saida_f16_funciona() {
    let backend = CpuBackend::default();
    let (rows, cols) = (16, 256);
    let weight = q4_k_weight(0x7707, rows, cols);
    let input = Tensor::from_f32(Shape::new(vec![cols]), values(0x7808, cols)).expect("entrada");
    backend
        .preload_linear_weights(&[&weight])
        .expect("preload linear");
    let mut out_f32 = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída F32");
    let mut out_f16 = Tensor::zeros_f16(Shape::new(vec![rows])).expect("saída F16");
    backend
        .mat_vec(&weight, &input, &mut out_f32)
        .expect("mat_vec F32");
    backend
        .mat_vec(&weight, &input, &mut out_f16)
        .expect("mat_vec F16");
    let converted: Vec<f32> = out_f16
        .as_f16()
        .expect("F16")
        .iter()
        .map(|value| value.to_f32())
        .collect();
    assert_close(&converted, out_f32.as_f32().expect("F32"), 1e-2);
    let stats = backend.repack_stats();
    if repack_available() {
        assert_eq!(stats.weights, 1);
        assert_eq!(stats.bytes, rows * cols / 256 * 144);
        assert!(stats.limit > 0);
        assert_eq!(stats.status, RepackStatus::Enabled);
    } else {
        assert_eq!(stats.weights, 0);
        assert_eq!(stats.bytes, 0);
        assert_eq!(stats.status, RepackStatus::NothingEligible);
    }
}

/// Peso Q8_0 `[rows, cols]` com bytes válidos (valores não importam ao repack).
fn q8_0_weight(rows: usize, cols: usize) -> Tensor {
    let bytes = vec![0u8; rows * cols / 32 * 34];
    Tensor::from_quantized(DType::Q8_0, Shape::new(vec![rows, cols]), bytes).expect("peso Q8_0")
}

#[test]
fn preload_fecha_repacks_tardios_fora_da_lista() {
    if !repack_available() {
        return;
    }
    let backend = CpuBackend::default();
    let listed = q4_k_weight(0x7B0B, 16, 256);
    let unlisted = q4_k_weight(0x7C0C, 16, 256);
    let unlisted_q8 = q8_0_weight(16, 64);
    backend
        .preload_linear_weights(&[&listed])
        .expect("preload linear");
    let before = backend.repack_stats();
    assert_eq!(before.status, RepackStatus::Enabled);
    assert_eq!(before.weights, 1);

    // Pesos fora da lista continuam corretos, mas não ganham cópia tardia.
    let input = Tensor::from_f32(Shape::new(vec![256]), values(0x7D0D, 256)).expect("entrada");
    let mut out = Tensor::zeros_f32(Shape::new(vec![16])).expect("saída");
    backend
        .mat_vec(&unlisted, &input, &mut out)
        .expect("mat_vec");
    assert!(out.as_f32().expect("F32").iter().all(|v| v.is_finite()));
    let q8_input = Tensor::from_f32(Shape::new(vec![64]), values(0x7E0E, 64)).expect("entrada Q8");
    let mut q8_out = Tensor::zeros_f32(Shape::new(vec![16])).expect("saída Q8");
    backend
        .mat_vec(&unlisted_q8, &q8_input, &mut q8_out)
        .expect("mat_vec Q8");
    let after = backend.repack_stats();
    assert_eq!(after.weights, 1);
    assert_eq!(after.bytes, before.bytes);
}

#[test]
fn orcamento_unico_soma_q4_k_e_q8_0() {
    if !repack_available() {
        return;
    }
    let q4 = q4_k_weight(0x7909, 16, 256); // 2304 bytes repackados
    let q8 = q8_0_weight(16, 64); // 1088 bytes repackados
    let q4_bytes = 16 * 256 / 256 * 144;
    let q8_bytes = 16 * 64 / 32 * 34;

    // Cabe os dois: tudo-ou-nada ligado.
    let fits = CpuBackend::with_repack_limit(1, q4_bytes + q8_bytes).expect("backend");
    fits.preload_linear_weights(&[&q4, &q8]).expect("preload");
    let stats = fits.repack_stats();
    assert_eq!(stats.status, RepackStatus::Enabled);
    assert_eq!(stats.weights, 2);
    assert_eq!(stats.bytes, q4_bytes + q8_bytes);
    assert_eq!(stats.limit, q4_bytes + q8_bytes);

    // Só o Q4_K caberia, mas o orçamento é único: nada é repackado e o
    // bloqueio impede repacks tardios durante a inferência.
    let tight = CpuBackend::with_repack_limit(1, q4_bytes).expect("backend");
    tight.preload_linear_weights(&[&q4, &q8]).expect("preload");
    let stats = tight.repack_stats();
    assert_eq!(stats.status, RepackStatus::OverBudget);
    assert_eq!(stats.weights, 0);
    assert_eq!(stats.bytes, 0);
    let input = Tensor::from_f32(Shape::new(vec![256]), values(0x7A0A, 256)).expect("entrada");
    let mut out = Tensor::zeros_f32(Shape::new(vec![16])).expect("saída");
    tight.mat_vec(&q4, &input, &mut out).expect("mat_vec");
    assert!(out.as_f32().expect("F32").iter().all(|v| v.is_finite()));
    assert_eq!(tight.repack_stats().weights, 0);

    // Limite zero desliga o repack.
    let off = CpuBackend::with_repack_limit(1, 0).expect("backend");
    off.preload_linear_weights(&[&q4]).expect("preload");
    let stats = off.repack_stats();
    assert_eq!(stats.status, RepackStatus::Disabled);
    assert_eq!(stats.weights, 0);
    assert_eq!(stats.bytes, 0);

    // Sem pesos elegíveis o estado é NothingEligible.
    let empty = CpuBackend::with_repack_limit(1, 1 << 20).expect("backend");
    empty.preload_linear_weights(&[]).expect("preload");
    assert_eq!(empty.repack_stats().status, RepackStatus::NothingEligible);
}
