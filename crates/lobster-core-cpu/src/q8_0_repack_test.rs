//! Paridade e microbenchmark do repack contra os kernels anteriores.

use lobster_core_tensor::DType;

use super::{Block, Packed, dot, quantize};

// Dados determinísticos com quants negativos e positivos.
fn fixture(groups: usize, blocks: usize) -> (Vec<u8>, Vec<f32>, Vec<Block>) {
    let mut weights = Vec::with_capacity(groups * 8 * blocks * 34);
    for block in 0..groups * 8 * blocks {
        weights.extend_from_slice(&0x3800u16.to_le_bytes());
        weights.extend((0..32).map(|i| (block * 31 + i * 17) as u8));
    }
    let values: Vec<f32> = (0..blocks * 32)
        .map(|i| ((i * 7 % 101) as f32 - 50.0) / 50.0)
        .collect();
    let input = quantize(&values).expect("ativação");
    (weights, values, input)
}

// Calcula oito linhas no layout anterior ou no inteiro por linha.
unsafe fn original(weights: &[u8], values: &[f32], input: &[Block], integer: bool) -> [f32; 8] {
    let bytes = input.len() * 34;
    std::array::from_fn(|row| {
        let w = &weights[row * bytes..(row + 1) * bytes];
        // SAFETY: o chamador detectou AVX2/FMA e os blocos são completos.
        unsafe {
            if integer {
                dot(w, input)
            } else {
                crate::simd_avx2::legacy_dot(w, values, DType::Q8_0)
            }
        }
    })
}

#[test]
fn repack_8x8_preserva_produtos() {
    if !crate::simd_avx2::f16c_available() {
        return;
    }
    let (mut weights, values, input) = fixture(1, 64);
    // Escalas diferentes por bloco verificam a associação entre linha e lane.
    for (index, block) in weights.chunks_exact_mut(34).enumerate() {
        let scale = [0x3400u16, 0x3800, 0x3c00, 0xb800][(index / 64 + index) % 4];
        block[..2].copy_from_slice(&scale.to_le_bytes());
    }
    let packed = Packed::new(&weights, 8, 2048, None).expect("repack");
    // SAFETY: F16C/AVX2/FMA foram detectados e os blocos têm forma completa.
    let (a, b, old) = unsafe {
        (
            original(&weights, &values, &input, true),
            packed.dot(0, &input),
            original(&weights, &values, &input, false),
        )
    };
    let error: f64 = a.iter().zip(b).map(|(a, b)| f64::from(a - b).powi(2)).sum();
    let norm: f64 = a.iter().map(|a| f64::from(*a).powi(2)).sum();
    assert!(error.sqrt() <= 1e-4 * norm.sqrt().max(1.0));
    assert!(old.iter().chain(b.iter()).all(|x| x.is_finite()));
}

#[test]
fn repack_rejeita_formas_e_tamanhos_invalidos() {
    assert!(Packed::new(&[], 0, 32, None).is_none());
    assert!(Packed::new(&[], 7, 32, None).is_none());
    assert!(Packed::new(&[], 8, 31, None).is_none());
    assert!(Packed::new(&[0; 271], 8, 32, None).is_none());
    assert!(Packed::new(&[], usize::MAX - 7, 64, None).is_none());
}

#[test]
#[ignore = "microbenchmark local em release"]
fn medir_repack_8x8() {
    if !crate::simd_avx2::f16c_available() {
        eprintln!("F16C indisponível");
        return;
    }
    let (weights, values, input) = fixture(256, 64);
    let start = std::time::Instant::now();
    let packed = Packed::new(&weights, 2048, 2048, None).expect("repack");
    eprintln!(
        "pack_ms={:.3} bytes={}",
        start.elapsed().as_secs_f64() * 1000.0,
        weights.len()
    );
    for round in 0..7 {
        for offset in 0..3 {
            let mode = (offset + round) % 3;
            let start = std::time::Instant::now();
            for _ in 0..30 {
                for (group, rows) in weights.chunks_exact(8 * 64 * 34).enumerate() {
                    // SAFETY: recursos e dimensões foram validados acima.
                    let result = unsafe {
                        if mode == 2 {
                            std::hint::black_box(&packed).dot(group, std::hint::black_box(&input))
                        } else {
                            original(
                                std::hint::black_box(rows),
                                std::hint::black_box(&values),
                                std::hint::black_box(&input),
                                mode == 1,
                            )
                        }
                    };
                    std::hint::black_box(result);
                }
            }
            eprintln!(
                "round={round} mode={mode} ms={:.3}",
                start.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
}
