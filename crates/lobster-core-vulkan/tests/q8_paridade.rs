//! Paridade bit a bit do kernel Q8_0 de um token contra o kernel empacotado
//! do CPU, com ativações construídas para cair em empates (ou vizinhos de
//! empate) no arredondamento dos quants.

mod common;

use common::{backend_or_skip, quantize};
use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};

// Vizinho representável seguinte (para cima e para baixo).
fn next_up(x: f32) -> f32 {
    if x == 0.0 {
        return f32::from_bits(1);
    }
    f32::from_bits(x.to_bits() + 1)
}
fn next_down(x: f32) -> f32 {
    if x == 0.0 {
        return -f32::from_bits(1);
    }
    f32::from_bits(x.to_bits() - 1)
}

#[test]
fn mat_vec_q8_0_bate_bit_a_bit_com_cpu_em_empates() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let rows = 8;
    let cols = 32;
    let raw = common::values(0x1234_5678, rows * cols);
    let peso = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![rows, cols]),
        quantize(DType::Q8_0, &raw),
    )
    .expect("peso");
    let cpu = CpuBackend::with_threads(1).expect("cpu");
    cpu.preload_linear_weights(&[&peso]).expect("repack cpu");

    let mut casos = 0usize;
    let mut falhas = 0usize;
    let mut primeiro = None;
    for amax in [1.0f32, 0.880295, 0.5, 2.227247, 0.125] {
        let d = amax / 127.0;
        for base in [
            0.5f32, 1.5, 2.5, 3.5, 4.5, 17.5, 34.5, 70.5, -0.5, -2.5, -19.5, -34.5,
        ] {
            let centro = base * d;
            for desloc in 0..5 {
                let mut v = centro;
                if desloc == 1 {
                    v = next_up(v);
                } else if desloc == 2 {
                    v = next_down(v);
                } else if desloc == 3 {
                    v = next_up(next_up(v));
                } else if desloc == 4 {
                    v = next_down(next_down(v));
                }
                let v = v.clamp(-amax, amax);
                let mut entrada = vec![0.0123f32; cols];
                entrada[0] = amax;
                entrada[1] = v;
                let input = common::t32(&[cols], &entrada);
                let mut og = Tensor::zeros_f32(Shape::new(vec![rows])).expect("gpu");
                let mut oc = Tensor::zeros_f32(Shape::new(vec![rows])).expect("cpu");
                vulkan.mat_vec(&peso, &input, &mut og).expect("gpu");
                cpu.mat_vec(&peso, &input, &mut oc).expect("cpu");
                casos += 1;
                let a = og.as_f32().unwrap();
                let b = oc.as_f32().unwrap();
                if a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
                    falhas += 1;
                    if primeiro.is_none() {
                        // Testa hipóteses de quant para o elemento 1 (índice do empate).
                        let mut h0 = entrada.clone();
                        h0[1] = 0.0;
                        let input0 = common::t32(&[cols], &h0);
                        let mut o0 = Tensor::zeros_f32(Shape::new(vec![rows])).expect("cpu0");
                        cpu.mat_vec(&peso, &input0, &mut o0).expect("cpu0");
                        let mut h1 = entrada.clone();
                        h1[1] = 0.5 * d;
                        let input1 = common::t32(&[cols], &h1);
                        let mut o1 = Tensor::zeros_f32(Shape::new(vec![rows])).expect("cpu1");
                        cpu.mat_vec(&peso, &input1, &mut o1).expect("cpu1");
                        primeiro = Some(format!(
                            "amax {amax} base {base} desloc {desloc} v {v:.9e} d {d:.9e}\n gpu {:?}\n cpu {:?}\n cpu_q0 {:?}\n cpu_q1 {:?}",
                            &a[..4],
                            &b[..4],
                            &o0.as_f32().unwrap()[..4],
                            &o1.as_f32().unwrap()[..4],
                        ));
                    }
                }
            }
        }
    }
    println!("casos {casos} falhas {falhas} primeiro {primeiro:?}");
    assert_eq!(falhas, 0, "primeiro caso divergente: {primeiro:?}");
}

// Vários blocos por linha: a cadeia sequencial de FMA do CPU (`sum =
// fma(bloco, escala, sum)`) precisa ser reproduzida na mesma ordem e fundida
// na GPU; qualquer arredondamento intermediário diverge em ~1e-7.
#[test]
fn mat_vec_q8_0_multibloco_bate_bit_a_bit_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let rows = 16;
    let cols = 128;
    let raw = common::values(0x9e37_79b9, rows * cols);
    let peso = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![rows, cols]),
        quantize(DType::Q8_0, &raw),
    )
    .expect("peso");
    let cpu = CpuBackend::with_threads(1).expect("cpu");
    cpu.preload_linear_weights(&[&peso]).expect("repack cpu");

    let mut falhas = 0usize;
    let mut primeiro = None;
    for seed in 0..20u64 {
        let entrada = common::values(seed.wrapping_mul(0x2545_f491).wrapping_add(7), cols);
        let input = common::t32(&[cols], &entrada);
        let mut og = Tensor::zeros_f32(Shape::new(vec![rows])).expect("gpu");
        let mut oc = Tensor::zeros_f32(Shape::new(vec![rows])).expect("cpu");
        vulkan.mat_vec(&peso, &input, &mut og).expect("gpu");
        cpu.mat_vec(&peso, &input, &mut oc).expect("cpu");
        let a = og.as_f32().unwrap();
        let b = oc.as_f32().unwrap();
        if a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
            falhas += 1;
            if primeiro.is_none() {
                let pior = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                primeiro = Some(format!("seed {seed} max |gpu-cpu| {pior:.3e}"));
            }
        }
    }
    println!("multibloco: casos 20 falhas {falhas} primeiro {primeiro:?}");
    assert_eq!(falhas, 0, "primeiro caso divergente: {primeiro:?}");
}

// Lote com mais de um token: o caminho Q8_0 do `mat_mul` usa o mesmo kernel
// por (linha, token), então cada linha do lote precisa bater bit a bit com o
// `mat_vec` do CPU para o token correspondente. `rows` é múltiplo de 8 para o
// CPU usar o kernel empacotado 8×8 (linhas fora desse múltiplo caem no kernel
// bruto, cuja soma em lanes diverge em 1 ULP).
#[test]
fn mat_mul_q8_0_lote_bate_bit_a_bit_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let rows = 16;
    let cols = 96;
    let batch = 3;
    let raw = common::values(0x0bad_c0de, rows * cols);
    let peso = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![rows, cols]),
        quantize(DType::Q8_0, &raw),
    )
    .expect("peso");
    let cpu = CpuBackend::with_threads(1).expect("cpu");
    cpu.preload_linear_weights(&[&peso]).expect("repack cpu");

    let entrada = common::values(0xfeed_face, batch * cols);
    let input = common::t32(&[batch, cols], &entrada);
    let mut out_gpu = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("gpu");
    vulkan
        .mat_mul(&peso, &input, &mut out_gpu)
        .expect("mat_mul gpu");
    let gpu = out_gpu.as_f32().unwrap();
    for token in 0..batch {
        let linha = common::t32(&[cols], &entrada[token * cols..(token + 1) * cols]);
        let mut out_cpu = Tensor::zeros_f32(Shape::new(vec![rows])).expect("cpu");
        cpu.mat_vec(&peso, &linha, &mut out_cpu).expect("cpu");
        let esperado = out_cpu.as_f32().unwrap();
        let obtido = &gpu[token * rows..(token + 1) * rows];
        for (linha_idx, (a, b)) in obtido.iter().zip(esperado).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "token {token} linha {linha_idx}: gpu {a} cpu {b}"
            );
        }
    }
}
