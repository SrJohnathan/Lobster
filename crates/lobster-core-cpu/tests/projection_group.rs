//! Paridade das projeções agrupadas com produtos individuais.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_k, q6_k};
use lobster_core_tensor::{DType, Shape, Tensor};

/// Gera blocos determinísticos com escalas e sinais variados.
fn weight(dtype: DType, rows: usize, cols: usize) -> Tensor {
    let values = std::array::from_fn::<_, 256, _>(|i| ((i * 17 % 67) as f32 - 33.0) / 67.0);
    let mut bytes = Vec::new();
    for block in 0..rows * (cols / 256) {
        let mut shifted = values;
        shifted.rotate_left(block % 256);
        if dtype == DType::Q4_K {
            let mut encoded = [0; q4_k::BLOCK_BYTES];
            q4_k::quantize_block(&shifted, &mut encoded);
            bytes.extend_from_slice(&encoded);
        } else {
            let mut encoded = [0; q6_k::BLOCK_BYTES];
            q6_k::quantize_block(&shifted, &mut encoded);
            bytes.extend_from_slice(&encoded);
        }
    }
    Tensor::from_quantized(dtype, Shape::new(vec![rows, cols]), bytes).expect("peso")
}

#[test]
fn grupo_misto_concorda_com_produtos_individuais() {
    let (rows, cols) = (256, 4096);
    let weights = [
        weight(DType::Q4_K, rows, cols),
        weight(DType::Q6_K, rows, cols),
        weight(DType::Q4_K, rows, cols),
    ];
    let input = Tensor::from_f32(
        Shape::new(vec![cols]),
        (0..cols)
            .map(|i| ((i * 13 % 41) as f32 - 20.0) / 21.0)
            .collect(),
    )
    .expect("entrada");
    let cpu = CpuBackend::with_threads(4).expect("pool");
    let mut outputs: Vec<_> = (0..3)
        .map(|_| Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída"))
        .collect();
    let mut products: Vec<_> = weights.iter().zip(outputs.iter_mut()).collect();
    cpu.mat_vec_group(&input, &mut products).expect("grupo");
    for (weight, output) in weights.iter().zip(outputs.iter()) {
        let mut reference = Tensor::zeros_f32(Shape::new(vec![rows])).expect("referência");
        cpu.mat_vec(weight, &input, &mut reference)
            .expect("produto");
        for (&actual, &expected) in output
            .as_f32()
            .expect("F32")
            .iter()
            .zip(reference.as_f32().expect("F32"))
        {
            assert!((actual - expected).abs() <= 1e-5 * (1.0 + expected.abs()));
        }
    }
}

#[test]
fn produtos_com_entradas_proprias_concordam_com_individuais() {
    // Mesmo formato dos `down` de um MoE: cada produto tem a própria entrada e
    // o total de trabalho passa do limiar de paralelização.
    let (rows, cols, count) = (256, 4096, 4);
    let weights: Vec<_> = (0..count)
        .map(|index| {
            let dtype = if index % 2 == 0 {
                DType::Q4_K
            } else {
                DType::Q6_K
            };
            weight(dtype, rows, cols)
        })
        .collect();
    let inputs: Vec<_> = (0..count)
        .map(|index| {
            Tensor::from_f32(
                Shape::new(vec![cols]),
                (0..cols)
                    .map(|i| ((i * (index + 7) % 43) as f32 - 21.0) / 22.0)
                    .collect(),
            )
            .expect("entrada")
        })
        .collect();
    let cpu = CpuBackend::with_threads(4).expect("pool");
    let mut outputs: Vec<_> = (0..count)
        .map(|_| Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída"))
        .collect();
    let mut products: Vec<_> = weights
        .iter()
        .zip(inputs.iter())
        .zip(outputs.iter_mut())
        .map(|((weight, input), output)| (weight, input, output))
        .collect();
    cpu.mat_vec_many(&mut products).expect("produtos");
    for ((weight, input), output) in weights.iter().zip(inputs.iter()).zip(outputs.iter()) {
        let mut reference = Tensor::zeros_f32(Shape::new(vec![rows])).expect("referência");
        cpu.mat_vec(weight, input, &mut reference).expect("produto");
        for (&actual, &expected) in output
            .as_f32()
            .expect("F32")
            .iter()
            .zip(reference.as_f32().expect("F32"))
        {
            assert!((actual - expected).abs() <= 1e-5 * (1.0 + expected.abs()));
        }
    }
}

#[test]
fn produtos_com_entradas_proprias_propagam_forma_invalida() {
    let cpu = CpuBackend::with_threads(2).expect("pool");
    let weight = weight(DType::Q4_K, 8, 256);
    let input = Tensor::from_f32(Shape::new(vec![256]), vec![0.25; 256]).expect("entrada");
    let mut output = Tensor::zeros_f32(Shape::new(vec![8])).expect("saída");
    cpu.mat_vec_many(&mut [(&weight, &input, &mut output)])
        .expect("um produto");
    let mut invalid = Tensor::zeros_f32(Shape::new(vec![7])).expect("saída");
    assert!(
        cpu.mat_vec_many(&mut [(&weight, &input, &mut invalid)])
            .is_err()
    );
    cpu.mat_vec_many(&mut []).expect("lista vazia");
}

#[test]
fn grupo_pequeno_aceita_f16_e_propaga_forma_invalida() {
    let cpu = CpuBackend::with_threads(2).expect("pool");
    let weight = weight(DType::Q4_K, 8, 256);
    let input = Tensor::from_f32(Shape::new(vec![256]), vec![0.25; 256]).expect("entrada");
    let mut output = Tensor::zeros_f16(Shape::new(vec![8])).expect("saída");
    cpu.mat_vec_group(&input, &mut [(&weight, &mut output)])
        .expect("fallback");
    let mut invalid = Tensor::zeros_f32(Shape::new(vec![7])).expect("saída");
    assert!(
        cpu.mat_vec_group(&input, &mut [(&weight, &mut invalid)])
            .is_err()
    );
    cpu.mat_vec_group(&input, &mut []).expect("grupo vazio");
}
