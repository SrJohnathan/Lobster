//! Testes dos kernels escalares para IQ4_NL, IQ4_XS e Q5_K.
//!
//! Os pesos são blocos sintéticos codificados no teste; o resultado do backend
//! é comparado com o mesmo produto calculado sobre o tensor decodificado para
//! F32, confirmando que strides de linha e tamanhos de bloco estão corretos.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{iq4_nl, iq4_xs, q5_k};
use lobster_core_tensor::{DType, F16, Shape, Tensor};

/// Cria bytes de `blocks` blocos determinísticos do tipo pedido.
fn raw_blocks(dtype: DType, blocks: usize) -> Vec<u8> {
    let size = dtype.block_bytes();
    let mut out = Vec::with_capacity(blocks * size);
    for index in 0..blocks {
        let mut block = vec![0u8; size];
        let scale = F16::from_f32(0.01 * (index % 7 + 1) as f32).to_bits();
        block[0..2].copy_from_slice(&scale.to_le_bytes());
        match dtype {
            DType::IQ4_NL => {
                for (j, slot) in block[2..].iter_mut().enumerate() {
                    *slot = ((index * 13 + j * 29) & 0xFF) as u8;
                }
            }
            DType::IQ4_XS => {
                block[2..4].copy_from_slice(&(((index * 37) & 0xFFFF) as u16).to_le_bytes());
                for (j, slot) in block[4..].iter_mut().enumerate() {
                    *slot = ((index * 7 + j * 43 + 5) & 0xFF) as u8;
                }
            }
            DType::Q5_K => {
                // `dmin` precisa ser um F16 finito; o resto pode ser aleatório.
                block[2..4].copy_from_slice(&F16::from_f32(0.005).to_bits().to_le_bytes());
                for (j, slot) in block[4..].iter_mut().enumerate() {
                    *slot = ((index * 11 + j * 17 + 1) & 0xFF) as u8;
                }
            }
            other => panic!("formato inesperado: {}", other.as_str()),
        }
        out.extend_from_slice(&block);
    }
    out
}

/// Monta peso quantizado e a versão densa equivalente.
fn pair(dtype: DType, rows: usize, cols: usize) -> (Tensor, Tensor) {
    let blocks = rows * cols / dtype.block_values();
    let shape = Shape::new(vec![rows, cols]);
    let quantized = Tensor::from_quantized(dtype, shape.clone(), raw_blocks(dtype, blocks))
        .expect("tensor quantizado");
    let dense = Tensor::from_f32(shape, quantized.to_f32()).expect("tensor denso");
    (quantized, dense)
}

fn values(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            unit * 2.0 - 1.0
        })
        .collect()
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

/// Tolerância relativa do produto quantizado contra o denso F32.
///
/// `Q5_K` e `IQ4_XS` usam o kernel AVX2 com ativações Q8_K: o erro de ~0,3%
/// por elemento se acumula sobre a soma dos módulos, que é muito maior que o
/// resultado por causa das cancelation; medido neste teste, fica em ~2% do
/// valor final. `IQ4_NL` continua no caminho escalar com ativação F32 e fica na
/// precisão do bloco (~1e-4). O teste ainda pega erro de layout, que aparece
/// como troca de sinal ou desvio de ordem de grandeza.
fn tolerance_for(dtype: DType) -> f32 {
    if dtype == DType::IQ4_NL { 1e-4 } else { 3e-2 }
}

#[test]
fn mat_vec_iq4_q5_bate_com_denso() {
    let backend = CpuBackend::default();
    for dtype in [DType::IQ4_NL, DType::IQ4_XS, DType::Q5_K] {
        let rows = 5;
        let cols = dtype.block_values() * 2;
        let (quantized, dense) = pair(dtype, rows, cols);
        let input =
            Tensor::from_f32(Shape::new(vec![cols]), values(0x1234, cols)).expect("entrada");
        let mut out_quant = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        let mut out_dense = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        backend
            .mat_vec(&quantized, &input, &mut out_quant)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        backend
            .mat_vec(&dense, &input, &mut out_dense)
            .expect("mat_vec denso");
        assert_close(
            out_quant.as_f32().expect("F32"),
            out_dense.as_f32().expect("F32"),
            tolerance_for(dtype),
        );
    }
}

#[test]
fn mat_mul_iq4_q5_bate_com_mat_vec() {
    let backend = CpuBackend::default();
    for dtype in [DType::IQ4_NL, DType::IQ4_XS, DType::Q5_K] {
        let rows = 3;
        let cols = dtype.block_values();
        let (quantized, _) = pair(dtype, rows, cols);
        let first = values(0x99, cols);
        let second = values(0x55, cols);
        let mut expected_first = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        let mut expected_second = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
        backend
            .mat_vec(
                &quantized,
                &Tensor::from_f32(Shape::new(vec![cols]), first.clone()).expect("entrada"),
                &mut expected_first,
            )
            .expect("mat_vec 1");
        backend
            .mat_vec(
                &quantized,
                &Tensor::from_f32(Shape::new(vec![cols]), second.clone()).expect("entrada"),
                &mut expected_second,
            )
            .expect("mat_vec 2");

        let mut batch = first;
        batch.extend_from_slice(&second);
        let input = Tensor::from_f32(Shape::new(vec![2, cols]), batch).expect("lote");
        let mut output = Tensor::zeros_f32(Shape::new(vec![2, rows])).expect("saída lote");
        backend
            .mat_mul(&quantized, &input, &mut output)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        let actual = output.as_f32().expect("F32");
        let mut expected = expected_first.as_f32().expect("F32").to_vec();
        expected.extend_from_slice(expected_second.as_f32().expect("F32"));
        assert_close(actual, &expected, 1e-6);
    }
}

#[test]
fn mat_mul_iq4_q5_lote_usa_group4_e_bate_com_mat_vec() {
    let backend = CpuBackend::default();
    for dtype in [DType::IQ4_XS, DType::Q5_K] {
        let rows = 5;
        let cols = dtype.block_values() * 2;
        let batch = 5;
        let (quantized, _) = pair(dtype, rows, cols);
        let input_data = values(0x7a, batch * cols);
        let input =
            Tensor::from_f32(Shape::new(vec![batch, cols]), input_data.clone()).expect("lote");
        let mut output = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída lote");
        backend
            .mat_mul(&quantized, &input, &mut output)
            .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
        let actual = output.as_f32().expect("F32").to_vec();
        for t in 0..batch {
            let row_input = Tensor::from_f32(
                Shape::new(vec![cols]),
                input_data[t * cols..(t + 1) * cols].to_vec(),
            )
            .expect("linha");
            let mut single = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
            backend
                .mat_vec(&quantized, &row_input, &mut single)
                .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
            assert_close(
                &actual[t * rows..(t + 1) * rows],
                single.as_f32().expect("F32"),
                1e-4,
            );
        }
    }
}

#[test]
fn embedding_iq4_nl_linha_ple_de_128_valores() {
    let backend = CpuBackend::default();
    let configs: [(DType, usize, usize); 3] = [
        (DType::IQ4_NL, 128, 32),
        (DType::IQ4_XS, 256, 256),
        (DType::Q5_K, 2048, 256),
    ];
    for (dtype, dim, rows) in configs {
        let (table, dense) = pair(dtype, rows, dim);
        for token in [0, rows - 1] {
            let mut out_quant = Tensor::zeros_f32(Shape::new(vec![dim])).expect("saída");
            let mut out_dense = Tensor::zeros_f32(Shape::new(vec![dim])).expect("saída");
            backend
                .embedding(&table, token, &mut out_quant)
                .unwrap_or_else(|err| panic!("{}: {err}", dtype.as_str()));
            backend
                .embedding(&dense, token, &mut out_dense)
                .expect("embedding denso");
            assert_close(
                out_quant.as_f32().expect("F32"),
                out_dense.as_f32().expect("F32"),
                1e-6,
            );
        }
    }
    // Gather direto de um bloco IQ4_NL mapeado, como no PLE.
    let bytes = raw_blocks(DType::IQ4_NL, 2);
    let mut single = [0u8; iq4_nl::BLOCK_BYTES];
    single.copy_from_slice(&bytes[..iq4_nl::BLOCK_BYTES]);
    let mut expected = [0.0f32; iq4_nl::BLOCK_VALUES];
    iq4_nl::dequantize_block(&single, &mut expected);
    assert_eq!(
        iq4_nl::block_at(&bytes, 1).expect("bloco 1").len(),
        expected.len()
    );
    let mut q5 = [0u8; q5_k::BLOCK_BYTES];
    q5[0..2].copy_from_slice(&F16::from_f32(1.0).to_bits().to_le_bytes());
    let mut xs = [0u8; iq4_xs::BLOCK_BYTES];
    xs[0..2].copy_from_slice(&F16::from_f32(1.0).to_bits().to_le_bytes());
    let mut vals = [0.0f32; 256];
    iq4_xs::dequantize_block(&xs, &mut vals);
    assert!(vals.iter().all(|value| value.is_finite()));
    let mut vals5 = [0.0f32; 256];
    q5_k::dequantize_block(&q5, &mut vals5);
    assert!(vals5.iter().all(|value| *value == 0.0));
}
