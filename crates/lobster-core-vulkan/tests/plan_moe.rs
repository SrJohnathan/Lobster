//! Testes das operações do plano Vulkan usadas pela fronteira do MoE (F4 de
//! `docs/qwen4-moe.md`): o produto denso F32 na ordem exata do CPU (roteador)
//! e o SwiGLU bit a bit igual ao kernel AVX2 do CPU (especialista
//! compartilhado).

mod common;

use common::{backend_or_skip, cpu, t32, values};
use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::{DType, Shape, Tensor};

/// Indica se o CPU usa os kernels AVX2/FMA que os shaders espelham bit a bit.
fn cpu_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Compara bit a bit quando o CPU tem AVX2/FMA; em outras CPUs exige apenas
/// proximidade numérica (o caminho escalar soma em outra ordem).
fn assert_mesmo_valor(got: f32, want: f32, contexto: &str) {
    if cpu_avx2() {
        assert_eq!(got.to_bits(), want.to_bits(), "{contexto}: {got} != {want}");
    } else {
        let tolerance = 1e-5 * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "{contexto}: {got} != {want}"
        );
    }
}

/// Roda `plan.mat_vec_dense_exact` sobre um peso F32 `[linhas, colunas]` e
/// devolve a saída do dispositivo.
fn dot_exato(
    vulkan: &lobster_core_vulkan::VulkanBackend,
    weight: &Tensor,
    input: &Tensor,
) -> Vec<f32> {
    let rows = weight.shape().dims()[0];
    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(input.shape().clone(), DType::F32)
        .expect("alloc entrada");
    plan.upload(input_id, input).expect("upload entrada");
    let output_id = plan
        .alloc(Shape::new(vec![rows]), DType::F32)
        .expect("alloc saída");
    plan.mat_vec_dense_exact(weight, input_id, output_id)
        .expect("mat_vec_dense_exact");
    plan.request_readback(output_id).expect("readback");
    plan.commit().expect("commit");
    let mut out = Tensor::zeros_f32(Shape::new(vec![rows])).expect("buffer saída");
    plan.read_output(output_id, &mut out).expect("read_output");
    out.as_f32().expect("F32").to_vec()
}

#[test]
fn dot_f32_exato_bate_com_cpu_bit_a_bit() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    // Formas do roteador real (256x2048) e formas com cauda (colunas que não
    // são múltiplas de 8), para exercitar o laço escalar da cauda.
    for (rows, cols) in [(256usize, 2048usize), (9, 100), (17, 260)] {
        let weight = t32(&[rows, cols], &values(0x0D07 + rows as u64, rows * cols));
        let input = t32(&[cols], &values(0x5A17 + cols as u64, cols));
        let mut expected = Tensor::zeros_f32(Shape::new(vec![rows])).expect("saída cpu");
        reference
            .mat_vec(&weight, &input, &mut expected)
            .expect("mat_vec cpu");
        let expected = expected.as_f32().expect("F32");
        let actual = dot_exato(&vulkan, &weight, &input);
        assert_eq!(actual.len(), expected.len());
        for (row, (got, want)) in actual.iter().zip(expected).enumerate() {
            assert_mesmo_valor(*got, *want, &format!("linha {row} de {rows}x{cols}"));
        }
    }
}

#[test]
fn swiglu_do_plano_bate_com_cpu_bit_a_bit() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference: CpuBackend = cpu();
    // Comprimentos múltiplos de 8 (o kernel AVX2 do CPU não tem cauda aqui),
    // com valores que cobrem a região linear e os extremos de `exp`. O limite
    // é ±80: acima de ~87 o recíproco de `1 + exp(-x)` fica subnormal e o
    // shader (que não preserva subnormais) zera o termo; a diferença fica
    // abaixo de 1e-36 e não altera nenhuma soma real.
    for len in [512usize, 2048] {
        let gate_values: Vec<f32> = values(0x6A7E, len).iter().map(|v| v * 12.0).collect();
        let mut gate_values = gate_values;
        gate_values[0] = 80.0;
        gate_values[1] = -80.0;
        gate_values[2] = 0.0;
        // `-0.0` fica de fora: `lob_div` devolve `+0.0` (o sinal do zero não
        // afeta nenhuma soma), e o kernel AVX2 devolve `-0.0`.
        gate_values[3] = 1.0;
        let up_values = values(0x0BEE, len);
        let gate = t32(&[len], &gate_values);
        let up = t32(&[len], &up_values);
        let mut expected = Tensor::zeros_f32(Shape::new(vec![len])).expect("saída cpu");
        reference
            .swiglu(&gate, &up, &mut expected)
            .expect("swiglu cpu");

        let mut plan = vulkan
            .begin_device_plan()
            .expect("plano")
            .expect("vulkan oferece plano");
        let gate_id = plan
            .alloc(Shape::new(vec![len]), DType::F32)
            .expect("alloc gate");
        plan.upload(gate_id, &gate).expect("upload gate");
        let up_id = plan
            .alloc(Shape::new(vec![len]), DType::F32)
            .expect("alloc up");
        plan.upload(up_id, &up).expect("upload up");
        let out_id = plan
            .alloc(Shape::new(vec![len]), DType::F32)
            .expect("alloc saída");
        plan.swiglu(gate_id, up_id, out_id).expect("swiglu plano");
        plan.request_readback(out_id).expect("readback");
        plan.commit().expect("commit");
        let mut actual = Tensor::zeros_f32(Shape::new(vec![len])).expect("buffer saída");
        plan.read_output(out_id, &mut actual).expect("read_output");
        let actual = actual.as_f32().expect("F32");
        let expected = expected.as_f32().expect("F32");
        for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
            assert_mesmo_valor(*got, *want, &format!("índice {index} (len {len})"));
        }
    }
}
