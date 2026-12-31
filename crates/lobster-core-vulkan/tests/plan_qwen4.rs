//! Testes das operações de hyper-connections e do produto Q8_0 exato no plano
//! Vulkan (F2 de `docs/qwen4-moe.md`).

mod common;

use common::{assert_close, backend_or_skip, quantize, t32, values};
use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};

#[test]
fn plano_q8_0_bate_com_cpu_em_escala_exata() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    // Linhas múltiplas de 8: é a forma que o CPU atende pelo kernel empacotado
    // 8x8 (cadeia serial de FMA por linha, a mesma do shader). Linhas fora
    // desse múltiplo caem no kernel legado, que acumula oito raias em paralelo
    // e fecha com `hsum` — outra ordem de arredondamento (ver teste de
    // tolerância abaixo).
    let (rows, cols) = (16usize, 64usize);
    let raw = values(0x5151, rows * cols);
    let weight = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![rows, cols]),
        quantize(DType::Q8_0, &raw),
    )
    .expect("peso Q8_0");
    let cpu_packed = CpuBackend::with_threads(1).expect("cpu");
    cpu_packed
        .preload_linear_weights(&[&weight])
        .expect("repack cpu");
    // Com máximo 127 a escala é exatamente 1 e os quants são inteiros: a
    // quantização no dispositivo não depende de divisão em ponto flutuante e
    // o resultado precisa ser bit a bit igual ao kernel empacotado do CPU.
    let mut entrada = vec![0.0f32; cols];
    for (i, slot) in entrada.iter_mut().enumerate() {
        *slot = ((i as i32 * 37) % 255 - 127) as f32;
    }
    entrada[0] = 127.0;
    let input = t32(&[cols], &entrada);
    let mut esperado = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída cpu");
    cpu_packed
        .mat_vec(&weight, &input, &mut esperado)
        .expect("mat_vec cpu");

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![cols]), DType::F32)
        .expect("alloc");
    plan.upload(input_id, &input).expect("upload");
    let output_id = plan
        .alloc(Shape::new(vec![rows]), DType::F32)
        .expect("alloc");
    plan.mat_vec(&weight, input_id, output_id)
        .expect("mat_vec plano");
    plan.request_readback(output_id).expect("readback");
    plan.commit().expect("commit");
    let mut obtido = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    plan.read_output(output_id, &mut obtido).expect("ler");
    drop(plan);
    for (index, (a, b)) in obtido
        .as_f32()
        .expect("F32")
        .iter()
        .zip(esperado.as_f32().expect("F32"))
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "índice {index}: {a} vs {b} (escala inteira deveria ser bit a bit igual)"
        );
    }
}

#[test]
fn plano_q8_0_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (rows, cols) = (12usize, 64usize);
    let raw = values(0x5151, rows * cols);
    let weight = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![rows, cols]),
        quantize(DType::Q8_0, &raw),
    )
    .expect("peso Q8_0");
    let cpu_packed = CpuBackend::with_threads(1).expect("cpu");
    cpu_packed
        .preload_linear_weights(&[&weight])
        .expect("repack cpu");
    let input = t32(&[cols], &values(0x6262, cols));
    let mut esperado = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída cpu");
    cpu_packed
        .mat_vec(&weight, &input, &mut esperado)
        .expect("mat_vec cpu");

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![cols]), DType::F32)
        .expect("alloc");
    plan.upload(input_id, &input).expect("upload");
    let output_id = plan
        .alloc(Shape::new(vec![rows]), DType::F32)
        .expect("alloc");
    plan.mat_vec(&weight, input_id, output_id)
        .expect("mat_vec plano");
    plan.request_readback(output_id).expect("readback");
    plan.commit().expect("commit");
    let mut obtido = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída");
    plan.read_output(output_id, &mut obtido).expect("ler");
    drop(plan);
    // A quantização da ativação roda no dispositivo: a divisão em f32 do
    // driver pode diferir do CPU em 1 ULP e desempatar um quant raro, o que
    // deixa o produto a ~1e-6 do CPU (paridade de top-1, não bit a bit).
    assert_close(
        obtido.as_f32().expect("F32"),
        esperado.as_f32().expect("F32"),
        1e-5,
    );
}

#[test]
fn plano_q8_0_lote_bate_com_cpu() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let (rows, cols, batch) = (8usize, 32usize, 2usize);
    let raw = values(0x7373, rows * cols);
    let weight = Tensor::from_quantized(
        DType::Q8_0,
        Shape::new(vec![rows, cols]),
        quantize(DType::Q8_0, &raw),
    )
    .expect("peso Q8_0");
    let cpu_packed = CpuBackend::with_threads(1).expect("cpu");
    cpu_packed
        .preload_linear_weights(&[&weight])
        .expect("repack cpu");
    let input = t32(&[batch, cols], &values(0x8484, batch * cols));
    let mut esperado = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída cpu");
    cpu_packed
        .mat_mul(&weight, &input, &mut esperado)
        .expect("mat_mul cpu");

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![batch, cols]), DType::F32)
        .expect("alloc");
    plan.upload(input_id, &input).expect("upload");
    let output_id = plan
        .alloc(Shape::new(vec![batch, rows]), DType::F32)
        .expect("alloc");
    plan.mat_mul(&weight, input_id, output_id)
        .expect("mat_mul plano");
    plan.request_readback(output_id).expect("readback");
    plan.commit().expect("commit");
    let mut obtido = Tensor::zeros_f32(Shape::new(vec![batch, rows])).expect("saída");
    plan.read_output(output_id, &mut obtido).expect("ler");
    drop(plan);
    assert_close(
        obtido.as_f32().expect("F32"),
        esperado.as_f32().expect("F32"),
        1e-5,
    );
}

#[test]
fn plano_hc_bate_com_referencia() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let streams = 4usize;
    let width = 16usize;
    let scale = 0.25f32;
    let xn = values(0x1111, streams * width);
    let gate = values(0x2222, streams * width);
    let residual = values(0x3333, streams * width);
    let block = values(0x4444, width);
    let inject = values(0x5555, streams);
    let norm_weight = values(0x6666, streams * width);
    let silu_in = values(0x7777, width);
    let epsilon = 1e-5f32;

    // Referências escalares.
    let mut norm_out = vec![0.0f32; streams * width];
    for group in 0..streams {
        let base = group * width;
        let mean: f32 = xn[base..base + width].iter().map(|v| v * v).sum::<f32>() / width as f32;
        let s = (mean + epsilon).sqrt().recip();
        for i in 0..width {
            norm_out[base + i] = xn[base + i] * s * norm_weight[base + i];
        }
    }
    let mut mixed = vec![0.0f32; width];
    for (g, slot) in mixed.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for s in 0..streams {
            let idx = s * width + g;
            sum = xn[idx].mul_add(1.0 / (1.0 + (-gate[idx]).exp()), sum);
        }
        *slot = sum * scale;
    }
    let mut combined = residual.clone();
    for s in 0..streams {
        let weight = 2.0 / (1.0 + (-inject[s]).exp());
        for g in 0..width {
            combined[s * width + g] += block[g] * weight;
        }
    }
    let silu_out: Vec<f32> = silu_in
        .iter()
        .map(|v| {
            let x = v * scale;
            x / (1.0 + (-x).exp())
        })
        .collect();

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let xn_id = plan
        .alloc(Shape::new(vec![streams, width]), DType::F32)
        .expect("alloc");
    plan.upload(xn_id, &t32(&[streams, width], &xn))
        .expect("upload");
    let gate_id = plan
        .alloc(Shape::new(vec![streams, width]), DType::F32)
        .expect("alloc");
    plan.upload(gate_id, &t32(&[streams, width], &gate))
        .expect("upload");
    let norm_id = plan
        .alloc(Shape::new(vec![streams, width]), DType::F32)
        .expect("alloc");
    plan.rms_norm_grouped(
        xn_id,
        &t32(&[streams * width], &norm_weight),
        width,
        epsilon,
        norm_id,
    )
    .expect("rms_norm_grouped");
    let mixed_id = plan
        .alloc(Shape::new(vec![width]), DType::F32)
        .expect("alloc");
    plan.hc_sigmoid_mix(xn_id, gate_id, streams, width, scale, mixed_id)
        .expect("hc_sigmoid_mix");
    let residual_id = plan
        .alloc(Shape::new(vec![streams, width]), DType::F32)
        .expect("alloc");
    plan.upload(residual_id, &t32(&[streams, width], &residual))
        .expect("upload");
    let block_id = plan
        .alloc(Shape::new(vec![width]), DType::F32)
        .expect("alloc");
    plan.upload(block_id, &t32(&[width], &block))
        .expect("upload");
    let inject_id = plan
        .alloc(Shape::new(vec![streams]), DType::F32)
        .expect("alloc");
    plan.upload(inject_id, &t32(&[streams], &inject))
        .expect("upload");
    plan.hc_combine(residual_id, block_id, inject_id, width)
        .expect("hc_combine");
    let silu_in_id = plan
        .alloc(Shape::new(vec![width]), DType::F32)
        .expect("alloc");
    plan.upload(silu_in_id, &t32(&[width], &silu_in))
        .expect("upload");
    let silu_out_id = plan
        .alloc(Shape::new(vec![width]), DType::F32)
        .expect("alloc");
    plan.silu_scaled(silu_in_id, scale, silu_out_id)
        .expect("silu_scaled");
    for id in [norm_id, mixed_id, residual_id, silu_out_id] {
        plan.request_readback(id).expect("readback");
    }
    plan.commit().expect("commit");
    let mut out = Tensor::zeros_f32(Shape::new(vec![streams * width])).expect("saída");
    plan.read_output(norm_id, &mut out).expect("ler norm");
    assert_close(out.as_f32().unwrap(), &norm_out, 1e-5);
    let mut out = Tensor::zeros_f32(Shape::new(vec![width])).expect("saída");
    plan.read_output(mixed_id, &mut out).expect("ler mixed");
    assert_close(out.as_f32().unwrap(), &mixed, 1e-5);
    let mut out = Tensor::zeros_f32(Shape::new(vec![streams * width])).expect("saída");
    plan.read_output(residual_id, &mut out)
        .expect("ler combine");
    assert_close(out.as_f32().unwrap(), &combined, 1e-5);
    let mut out = Tensor::zeros_f32(Shape::new(vec![width])).expect("saída");
    plan.read_output(silu_out_id, &mut out).expect("ler silu");
    assert_close(out.as_f32().unwrap(), &silu_out, 1e-5);
    drop(plan);
}

// Formas com linhas fora do múltiplo de 8 (o CPU cai no kernel Q8_0 bruto):
// o plano tem de bater bit a bit com o CPU, como nas formas múltiplas de 8.
#[test]
fn plano_q8_0_bate_com_cpu_em_linhas_fora_do_multiplo_de_8() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let cpu = CpuBackend::with_threads(1).expect("cpu");
    for (rows, cols) in [(12usize, 64usize), (16, 64), (260, 64), (260, 8192)] {
        let raw = values(0x5151 + rows as u64, rows * cols);
        let weight = Tensor::from_quantized(
            DType::Q8_0,
            Shape::new(vec![rows, cols]),
            quantize(DType::Q8_0, &raw),
        )
        .expect("peso");
        let input_values = values(0x6262 + rows as u64, cols);
        let input = t32(&[cols], &input_values);
        let mut cpu_out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saida");
        cpu.mat_vec(&weight, &input, &mut cpu_out)
            .expect("cpu mat_vec");
        let mut plan = vulkan.begin_device_plan().expect("plano").expect("plano");
        let input_id = plan
            .alloc(Shape::new(vec![cols]), DType::F32)
            .expect("alloc");
        plan.upload(input_id, &input).expect("upload");
        let out_id = plan
            .alloc(Shape::new(vec![rows]), DType::F32)
            .expect("alloc");
        plan.mat_vec(&weight, input_id, out_id).expect("mat_vec");
        plan.request_readback(out_id).expect("rb");
        plan.commit().expect("commit");
        let mut out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saida");
        plan.read_output(out_id, &mut out).expect("ler");
        drop(plan);
        let actual = out.as_f32().expect("F32");
        let expected = cpu_out.as_f32().expect("F32");
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "rows {rows} cols {cols} linha {index}: {a} vs {e}"
            );
        }
    }
}
