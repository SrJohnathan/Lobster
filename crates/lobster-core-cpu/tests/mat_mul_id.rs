//! Paridade do `mat_mul_id` agrupado com os produtos individuais.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_k, q5_k, q6_k, q8_0};
use lobster_core_tensor::{DType, Shape, Tensor};

fn values(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * 0.3
        })
        .collect()
}

fn quantize(dtype: DType, values: &[f32]) -> Vec<u8> {
    let mut data = vec![0u8; values.len() / dtype.block_values() * dtype.block_bytes()];
    let result = match dtype {
        DType::Q4_K => q4_k::quantize_row(values, &mut data),
        DType::Q5_K => q5_k::quantize_row(values, &mut data),
        DType::Q6_K => q6_k::quantize_row(values, &mut data),
        DType::Q8_0 => q8_0::quantize_row(values, &mut data),
        other => panic!("formato não suportado no teste: {}", other.as_str()),
    };
    result.expect("quantizar");
    data
}

fn weight(dtype: DType, rows: usize, cols: usize, seed: u64) -> Tensor {
    let raw = values(seed, rows * cols);
    Tensor::from_quantized(dtype, Shape::new(vec![rows, cols]), quantize(dtype, &raw))
        .expect("peso")
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let limit = tolerance * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= limit,
            "{label}[{index}]: obtido {a}, esperado {e} (limite {limit})"
        );
    }
}

#[test]
fn mat_mul_id_k_quant_bate_com_produtos_individuais() {
    let cpu = CpuBackend::with_repack_limit(4, 0).expect("pool");
    let (rows, cols) = (256, 512);
    let weights = [
        weight(DType::Q4_K, rows, cols, 0x101),
        weight(DType::Q5_K, rows, cols, 0x102),
        weight(DType::Q6_K, rows, cols, 0x103),
        weight(DType::Q5_K, rows, cols, 0x104),
    ];
    let input_rows = 5;
    let input = Tensor::from_f32(
        Shape::new(vec![input_rows, cols]),
        values(0x201, input_rows * cols),
    )
    .expect("entrada");
    // Repete especialistas e usa row_map fora de ordem, como o MoE agrupado.
    // Contagens por especialista: 0 -> 5 (grupo de 4 + sobra 1), 1 -> 1
    // (caminho de um token), 2 -> 3 e 3 -> 2 (sobras completadas no quarteto).
    let ids = [0usize, 2, 0, 1, 0, 2, 2, 3, 0, 3, 0];
    let row_map = [4usize, 0, 1, 2, 3, 4, 2, 0, 1, 3, 0];
    let n_out = ids.len();
    let mut output = Tensor::zeros_f32(Shape::new(vec![n_out, rows])).expect("saída");
    cpu.mat_mul_id(&weights, &input, &row_map, &ids, &mut output)
        .expect("mat_mul_id");
    let input_data = input.as_f32().expect("F32");
    let actual = output.as_f32().expect("F32");
    for assignment in 0..n_out {
        let row = row_map[assignment];
        let row_input = Tensor::from_f32(
            Shape::new(vec![cols]),
            input_data[row * cols..(row + 1) * cols].to_vec(),
        )
        .expect("linha");
        let mut reference = Tensor::zeros_f32(Shape::new(vec![rows])).expect("referência");
        cpu.mat_vec(&weights[ids[assignment]], &row_input, &mut reference)
            .expect("mat_vec individual");
        assert_close(
            &actual[assignment * rows..(assignment + 1) * rows],
            reference.as_f32().expect("F32"),
            1e-5,
            &format!("atribuição {assignment}"),
        );
    }
}

#[test]
fn mat_mul_id_q8_0_bate_com_produtos_individuais() {
    let cpu = CpuBackend::with_repack_limit(4, 0).expect("pool");
    let (rows, cols) = (256, 512);
    let weights = [
        weight(DType::Q8_0, rows, cols, 0x111),
        weight(DType::Q8_0, rows, cols, 0x112),
    ];
    let input_rows = 4;
    let input = Tensor::from_f32(
        Shape::new(vec![input_rows, cols]),
        values(0x211, input_rows * cols),
    )
    .expect("entrada");
    let ids = [0usize, 1, 0, 0, 1, 0];
    let row_map = [3usize, 0, 1, 2, 3, 0];
    let n_out = ids.len();
    let mut output = Tensor::zeros_f32(Shape::new(vec![n_out, rows])).expect("saída");
    cpu.mat_mul_id(&weights, &input, &row_map, &ids, &mut output)
        .expect("mat_mul_id Q8_0");
    let input_data = input.as_f32().expect("F32");
    let actual = output.as_f32().expect("F32");
    for assignment in 0..n_out {
        let row = row_map[assignment];
        let row_input = Tensor::from_f32(
            Shape::new(vec![cols]),
            input_data[row * cols..(row + 1) * cols].to_vec(),
        )
        .expect("linha");
        let mut reference = Tensor::zeros_f32(Shape::new(vec![rows])).expect("referência");
        cpu.mat_vec(&weights[ids[assignment]], &row_input, &mut reference)
            .expect("mat_vec individual");
        assert_close(
            &actual[assignment * rows..(assignment + 1) * rows],
            reference.as_f32().expect("F32"),
            1e-5,
            &format!("Q8_0 atribuição {assignment}"),
        );
    }
}

#[test]
fn mat_mul_id_rejeita_indices_e_formas_e_aceita_fallback() {
    let cpu = CpuBackend::with_repack_limit(2, 0).expect("pool");
    let (rows, cols) = (256, 256);
    let weights = [
        weight(DType::Q4_K, rows, cols, 0x301),
        weight(DType::Q5_K, rows, cols, 0x302),
    ];
    let input =
        Tensor::from_f32(Shape::new(vec![2, cols]), values(0x303, 2 * cols)).expect("entrada");
    let mut output = Tensor::zeros_f32(Shape::new(vec![2, rows])).expect("saída");
    assert!(
        cpu.mat_mul_id(&weights, &input, &[0, 1], &[0, 2], &mut output)
            .is_err()
    );
    assert!(
        cpu.mat_mul_id(&weights, &input, &[0, 2], &[0, 1], &mut output)
            .is_err()
    );
    assert!(
        cpu.mat_mul_id(&weights, &input, &[0], &[0, 1], &mut output)
            .is_err()
    );
    // Saída F16 não entra no caminho agrupado e cai no fallback por especialista.
    let mut f16 = Tensor::zeros_f16(Shape::new(vec![2, rows])).expect("saída F16");
    cpu.mat_mul_id(&weights, &input, &[0, 1], &[0, 1], &mut f16)
        .expect("fallback F16");
    assert!(f16.as_f16().is_some());
}
