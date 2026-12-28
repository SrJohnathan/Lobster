//! Paridade do `mat_mul_group` Q8_0 em lote com produtos individuais.

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::q8_0;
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

fn weight(rows: usize, cols: usize, seed: u64) -> Tensor {
    let raw = values(seed, rows * cols);
    let mut data = vec![0u8; rows * cols / q8_0::BLOCK_VALUES * q8_0::BLOCK_BYTES];
    q8_0::quantize_row(&raw, &mut data).expect("quantizar Q8_0");
    Tensor::from_quantized(DType::Q8_0, Shape::new(vec![rows, cols]), data).expect("peso")
}

#[test]
fn mat_mul_group_q8_0_bate_com_produtos_individuais() {
    let cpu = CpuBackend::with_repack_limit(4, 0).expect("pool");
    let (rows, cols, batch) = (64usize, 256usize, 5usize);
    let weights = [weight(rows, cols, 0x401), weight(rows, cols, 0x402)];
    let input = Tensor::from_f32(Shape::new(vec![batch, cols]), values(0x403, batch * cols))
        .expect("entrada");
    let mut outputs = [
        Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída 0"),
        Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída 1"),
    ];
    let [out0, out1] = &mut outputs;
    cpu.mat_mul_group(&input, &mut [(&weights[0], out0), (&weights[1], out1)])
        .expect("mat_mul_group");
    for (weight, output) in weights.iter().zip(outputs.iter()) {
        let mut reference = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("referência");
        cpu.mat_mul(weight, &input, &mut reference)
            .expect("mat_mul individual");
        for (a, e) in output
            .as_f32()
            .expect("F32")
            .iter()
            .zip(reference.as_f32().expect("F32"))
        {
            assert!((a - e).abs() <= 1e-5 * (1.0 + e.abs()), "{a} vs {e}");
        }
    }
}
