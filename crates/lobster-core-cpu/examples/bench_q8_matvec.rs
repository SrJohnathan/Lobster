//! Mede o matvec Q8_0 do Lobster com pesos brutos de uma matriz GGUF.

use std::hint::black_box;
use std::time::Instant;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 6 {
        return Err("uso: bench_q8_matvec pesos.bin linhas colunas threads repetições".into());
    }
    let rows: usize = args[2].parse()?;
    let cols: usize = args[3].parse()?;
    let threads: usize = args[4].parse()?;
    let repeats: usize = args[5].parse()?;
    if rows == 0 || cols == 0 || threads == 0 || repeats == 0 {
        return Err("dimensões, threads e repetições precisam ser positivas".into());
    }
    let weight = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![rows, cols]),
        std::fs::read(&args[1])?,
    )?;
    let input = Tensor::from_f32(
        Shape::new(vec![cols]),
        (0..cols)
            .map(|i| ((i * 7 % 31) as f32 - 15.0) / 16.0)
            .collect(),
    )?;
    let cpu = CpuBackend::with_threads(threads)?;
    let mut output = Tensor::zeros_f32(Shape::new(vec![rows]))?;
    cpu.mat_vec(&weight, &input, &mut output)?;
    let start = Instant::now();
    for _ in 0..repeats {
        cpu.mat_vec(black_box(&weight), black_box(&input), &mut output)?;
        black_box(&output);
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / repeats as f64;
    let values = output.as_f32().ok_or("saída F32 ausente")?;
    let checksum: f64 = values.iter().map(|&x| f64::from(x)).sum();
    println!("{{\"ms\":{ms},\"checksum\":{checksum}}}");
    Ok(())
}
