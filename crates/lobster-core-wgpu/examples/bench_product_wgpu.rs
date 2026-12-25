//! Benchmark reproduzível de produto matriz-vetor/matriz-matriz no backend WGPU.
//!
//! Compara o backend WGPU com o CPU de referência em matrizes densas F32 e
//! quantizadas (Q8_0, Q4_0, Q4_K, Q6_K), separando upload, despacho/sync e
//! download medidos pelo backend, além do tempo total e da memória temporária.
//!
//! Uso: `cargo run --release -p lobster-core-wgpu --example bench_product_wgpu -- [rows] [cols] [batch] [iters]`
//! (`cols` precisa ser múltiplo de 256, o bloco de Q4_K/Q6_K).

use std::error::Error;
use std::time::Instant;

use lobster_core_backend::{Backend, BackendError};
use lobster_core_cpu::CpuBackend;
use lobster_core_quant::{q4_0, q4_k, q6_k, q8_0};
use lobster_core_tensor::{DType, Shape, Tensor};
use lobster_core_wgpu::{WgpuBackend, WgpuError};

const BLOCK_COLS: usize = 256;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let rows = parse_arg(&args, 1, 1024)?;
    let cols = parse_arg(&args, 2, 1024)?;
    let batch = parse_arg(&args, 3, 4)?;
    let iters = parse_arg(&args, 4, 5)?;
    if rows == 0 || cols == 0 || batch == 0 || iters == 0 {
        return Err("rows, cols, batch e iters precisam ser positivos".into());
    }
    if cols % BLOCK_COLS != 0 {
        return Err(format!("cols precisa ser múltiplo de {BLOCK_COLS}").into());
    }
    let gpu = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(WgpuError::Unavailable(reason)) => {
            eprintln!("WGPU indisponível: {reason}");
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    };
    let info = gpu.device_info();
    println!(
        "device: name={:?} backend={} type={} vendor=0x{:04x} device=0x{:04x} driver={:?} driver_info={:?} max_storage_binding={}",
        info.device_name,
        info.backend,
        info.device_type,
        info.vendor_id,
        info.device_id,
        info.driver,
        info.driver_info,
        info.max_storage_buffer_binding_size
    );
    println!("shape: rows={rows} cols={cols} batch={batch} iters={iters}");
    println!(
        "{:<20} {:>10} {:>11} {:>8} {:>9} {:>9} {:>10} {:>10} {:>9} {:>9} {:>9} {:>7} {:>10} {:>10}",
        "caso",
        "up_B/op",
        "down_B/op",
        "bufs/op",
        "up_ms",
        "disp_ms",
        "down_ms",
        "total_ms",
        "cpu_ms",
        "wall_ms",
        "cold_ms",
        "hit%",
        "cache_KiB",
        "peak_KiB"
    );

    let cpu = CpuBackend::default();
    let raw = values(0x5eed, rows * cols);
    let input_vec = Tensor::from_f32(Shape::new(vec![cols]), values(0x1234, cols))?;
    let input_batch =
        Tensor::from_f32(Shape::new(vec![batch, cols]), values(0x5678, batch * cols))?;
    let dense = Tensor::from_f32(Shape::new(vec![rows, cols]), raw.clone())?;
    bench_case(
        "dense_f32 mat_vec",
        &gpu,
        &cpu,
        &dense,
        &input_vec,
        None,
        iters,
    )?;
    bench_case(
        "dense_f32 mat_mul",
        &gpu,
        &cpu,
        &dense,
        &input_batch,
        Some(batch),
        iters,
    )?;
    for dtype in [DType::Q8_0, DType::Q4_0, DType::Q4_K, DType::Q6_K] {
        let weight = quantized_tensor(dtype, rows, cols, &raw)?;
        let vec_label = format!("{} mat_vec", dtype.as_str());
        bench_case(&vec_label, &gpu, &cpu, &weight, &input_vec, None, iters)?;
        let batch_label = format!("{} mat_mul", dtype.as_str());
        bench_case(
            &batch_label,
            &gpu,
            &cpu,
            &weight,
            &input_batch,
            Some(batch),
            iters,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bench_case(
    label: &str,
    gpu: &WgpuBackend,
    cpu: &CpuBackend,
    weight: &Tensor,
    input: &Tensor,
    batch: Option<usize>,
    iters: usize,
) -> Result<(), Box<dyn Error>> {
    let rows = weight.shape().dims()[0];
    let out_shape = match batch {
        Some(batch) => Shape::new(vec![batch, rows]),
        None => Shape::new(vec![rows]),
    };
    let mut cpu_output = Tensor::zeros_f32(out_shape.clone())?;
    let mut gpu_output = Tensor::zeros_f32(out_shape)?;
    let run_cpu = |backend: &CpuBackend, output: &mut Tensor| -> Result<(), BackendError> {
        match batch {
            Some(_) => backend.mat_mul(weight, input, output),
            None => backend.mat_vec(weight, input, output),
        }
    };
    let run_gpu = |backend: &WgpuBackend, output: &mut Tensor| -> Result<(), BackendError> {
        match batch {
            Some(_) => backend.mat_mul(weight, input, output),
            None => backend.mat_vec(weight, input, output),
        }
    };

    run_cpu(cpu, &mut cpu_output)?;
    let cpu_start = Instant::now();
    for _ in 0..iters {
        run_cpu(cpu, &mut cpu_output)?;
    }
    let cpu_ns = elapsed_ns(cpu_start);

    let cold_start = Instant::now();
    run_gpu(gpu, &mut gpu_output)?;
    let cold_ns = elapsed_ns(cold_start);
    gpu.reset_metrics();
    let wall_start = Instant::now();
    for _ in 0..iters {
        run_gpu(gpu, &mut gpu_output)?;
    }
    let wall_ns = elapsed_ns(wall_start);
    let metrics = gpu.metrics();
    let calls = iters as u64;
    let cache_lookups = metrics.weight_cache_hits + metrics.weight_cache_misses;
    let hit_percent = if cache_lookups == 0 {
        0.0
    } else {
        metrics.weight_cache_hits as f64 * 100.0 / cache_lookups as f64
    };
    println!(
        "{:<20} {:>10.0} {:>11.0} {:>8.1} {:>9.3} {:>9.3} {:>10.3} {:>10.3} {:>9.3} {:>9.3} {:>9.3} {:>7.1} {:>10} {:>10}",
        label,
        metrics.upload_bytes as f64 / calls as f64,
        metrics.download_bytes as f64 / calls as f64,
        metrics.buffers_allocated as f64 / calls as f64,
        ms_per(metrics.upload_ns, calls),
        ms_per(metrics.dispatch_ns, calls),
        ms_per(metrics.download_ns, calls),
        ms_per(metrics.total_ns, calls),
        ms_per(cpu_ns, calls),
        ms_per(wall_ns, calls),
        ms_per(cold_ns, 1),
        hit_percent,
        metrics.weight_cache_bytes / 1024,
        metrics.peak_live_buffer_bytes / 1024
    );
    Ok(())
}

fn quantized_tensor(
    dtype: DType,
    rows: usize,
    cols: usize,
    raw: &[f32],
) -> Result<Tensor, Box<dyn Error>> {
    let block_values = dtype.block_values();
    let block_bytes = dtype.block_bytes();
    let mut data = vec![0u8; raw.len() / block_values * block_bytes];
    let result = match dtype {
        DType::Q8_0 => q8_0::quantize_row(raw, &mut data),
        DType::Q4_0 => q4_0::quantize_row(raw, &mut data),
        DType::Q4_K => q4_k::quantize_row(raw, &mut data),
        DType::Q6_K => q6_k::quantize_row(raw, &mut data),
        other => return Err(format!("formato não quantizado: {}", other.as_str()).into()),
    };
    result.map_err(|err| format!("falha ao quantizar {}: {err}", dtype.as_str()))?;
    Ok(Tensor::from_quantized(
        dtype,
        Shape::new(vec![rows, cols]),
        data,
    )?)
}

fn parse_arg(args: &[String], index: usize, default: usize) -> Result<usize, Box<dyn Error>> {
    match args.get(index) {
        Some(raw) => Ok(raw
            .parse::<usize>()
            .map_err(|_| format!("argumento inválido: {raw}"))?),
        None => Ok(default),
    }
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

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

fn ms_per(ns: u64, calls: u64) -> f64 {
    ns as f64 / calls as f64 / 1_000_000.0
}
