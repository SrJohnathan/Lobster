//! Testes de paridade bit a bit das operações do plano Vulkan da F2 contra
//! os kernels do CPU (AVX2 e escalares) em dados sintéticos.
//!
//! Requer GPU Vulkan; os testes retornam sem falhar quando não há Vulkan.

use lobster_core_backend::Backend;
use lobster_core_tensor::{DType, Shape, Tensor};
use lobster_core_vulkan::VulkanBackend;

// Gera valores pseudoaleatórios determinísticos no intervalo [lo, hi].
fn valores(semente: u32, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut estado = semente.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            estado ^= estado << 13;
            estado ^= estado >> 17;
            estado ^= estado << 5;
            let u = (estado >> 8) as f32 / 16777216.0;
            lo + (hi - lo) * u
        })
        .collect()
}

// Envia um vetor F32 ao plano.
fn enviar(
    plan: &mut dyn lobster_core_backend::DevicePlan,
    data: &[f32],
) -> lobster_core_backend::DeviceTensorId {
    let id = plan
        .alloc(Shape::new(vec![data.len()]), DType::F32)
        .expect("alloc");
    let host = Tensor::from_f32(Shape::new(vec![data.len()]), data.to_vec()).expect("host");
    plan.upload(id, &host).expect("upload");
    id
}

// Lê um vetor F32 do plano.
fn ler(
    plan: &mut dyn lobster_core_backend::DevicePlan,
    id: lobster_core_backend::DeviceTensorId,
    len: usize,
) -> Vec<f32> {
    let mut out = Tensor::zeros_f32(Shape::new(vec![len])).expect("saída");
    plan.read_output(id, &mut out).expect("ler");
    out.as_f32().expect("F32").to_vec()
}

// Conta elementos com bits diferentes e devolve (n, max ULP).
fn diferencas_bits(a: &[f32], b: &[f32]) -> (usize, u32) {
    let mut n = 0usize;
    let mut max_ulp = 0u32;
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            n += 1;
            let ix = x.to_bits() as i32;
            let iy = y.to_bits() as i32;
            let d = if (ix < 0) == (iy < 0) {
                (ix - iy).unsigned_abs()
            } else {
                (x.abs().to_bits() as i64 - y.abs().to_bits() as i64).unsigned_abs() as u32
            };
            max_ulp = max_ulp.max(d);
        }
    }
    (n, max_ulp)
}

#[test]
fn probe_aritmetica_wgsl() {
    let Some(gpu) = VulkanBackend::new().ok() else {
        return;
    };
    if gpu.begin_device_plan().expect("plano").is_none() {
        return;
    }
    let n = 16384usize;
    let a = valores(0x1234, n, -80.0, 80.0);
    let b: Vec<f32> = valores(0x5678, n, 0.01, 80.0);
    let c = valores(0x9abc, n, -80.0, 80.0);
    let pos: Vec<f32> = valores(0xdef0, n, 0.0001, 80.0);
    let mut entrada = Vec::with_capacity(3 * n);
    for i in 0..n {
        entrada.push(a[i]);
        entrada.push(b[i]);
        entrada.push(c[i]);
    }
    let mut entrada_pos = Vec::with_capacity(3 * n);
    for i in 0..n {
        entrada_pos.push(pos[i]);
        entrada_pos.push(b[i]);
        entrada_pos.push(c[i]);
    }
    let rodar = |mode: u32, entrada: &[f32]| -> Vec<f32> {
        let mut plan = gpu.begin_device_plan().expect("plano").expect("plano");
        let input = enviar(&mut *plan, entrada);
        let output = plan
            .alloc(Shape::new(vec![entrada.len()]), DType::F32)
            .expect("alloc");
        plan.silu_scaled(input, mode as f32, output).expect("silu");
        plan.request_readback(output).expect("rb");
        plan.commit().expect("commit");
        let mut out = ler(&mut *plan, output, entrada.len());
        out.truncate(n);
        out
    };
    let relatar = |nome: &str, obtido: &[f32], esperado: &[f32]| {
        let (dif, ulp) = diferencas_bits(obtido, esperado);
        println!("{nome}: bits dif {dif}/{n} | max ULP {ulp}");
        let mut mostrados = 0;
        for (&x, &y) in obtido.iter().zip(esperado) {
            if x.to_bits() != y.to_bits() && mostrados < 2 {
                println!(
                    "  got={:.9e} ({:08x}) esp={:.9e} ({:08x})",
                    x,
                    x.to_bits(),
                    y,
                    y.to_bits()
                );
                mostrados += 1;
            }
        }
    };

    let got = rodar(16, &entrada);
    let esp: Vec<f32> = (0..n).map(|i| (a[i] * b[i]) + c[i]).collect();
    relatar("fma(a,b,0)+c (mul nao fundido)", &got, &esp);

    let got = rodar(17, &entrada);
    let esp: Vec<f32> = (0..n).map(|i| 1.0 / a[i]).collect();
    relatar("recip refinado 1/a", &got, &esp);

    let got = rodar(18, &entrada);
    let esp: Vec<f32> = (0..n).map(|i| a[i] / b[i]).collect();
    relatar("div markstein 1 passo", &got, &esp);

    let got = rodar(19, &entrada);
    let esp: Vec<f32> = (0..n).map(|i| a[i] / b[i]).collect();
    relatar("div markstein 2 passos", &got, &esp);

    let got = rodar(20, &entrada_pos);
    let esp: Vec<f32> = (0..n).map(|i| pos[i].sqrt()).collect();
    relatar("sqrt cru", &got, &esp);

    let got = rodar(21, &entrada_pos);
    let esp: Vec<f32> = (0..n).map(|i| pos[i].sqrt()).collect();
    relatar("sqrt refinado", &got, &esp);

    let got = rodar(23, &entrada_pos);
    let esp: Vec<f32> = (0..n).map(|i| pos[i].sqrt().recip()).collect();
    relatar("1/sqrt refinado", &got, &esp);

    let got = rodar(24, &entrada);
    let esp: Vec<f32> = (0..n).map(|i| super::super::math::exp(a[i])).collect();
    relatar("exp cephes wgsl x rust", &got, &esp);

    let got = rodar(26, &entrada);
    let esp: Vec<f32> = (0..n).map(|i| (a[i] * b[i]) + c[i]).collect();
    relatar("mul opaco (xor) + c", &got, &esp);

    let got = rodar(27, &entrada);
    let esp: Vec<f32> = (0..n).map(|i| a[i] - (b[i] * c[i])).collect();
    relatar("a - mul opaco (xor)", &got, &esp);
}
