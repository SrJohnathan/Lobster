//! Testes bit a bit dos kernels do plano Vulkan do Qwen4 contra o caminho
//! CPU (F3): quantização Q8_0 da ativação, conv+SiLU, norma com gate e
//! atenção selecionada lendo K/V q4_0.
//!
//! Os testes pulam quando o ambiente não oferece Vulkan. O driver de teste
//! (AMD) reassocia somas e cadeias de FMA com fast-math; os shaders usam
//! `lob_mul`/`lob_bar` para materializar cada arredondamento e estes testes
//! travam a paridade bit a bit com o CPU.

use lobster_core_backend::{Backend, DevicePlan, DeviceTensorId};
use lobster_core_quant::q8_0;
use lobster_core_tensor::{DType, F16, Shape, Tensor};
use lobster_core_vulkan::{VulkanBackend, VulkanError};

use super::super::device_forward;
use super::super::math;

// Backend Vulkan ou `None` quando o ambiente não tem Vulkan.
fn vulkan_or_skip() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(backend) => Some(backend),
        Err(VulkanError::Unavailable(reason)) => {
            eprintln!("teste ignorado: Vulkan indisponível ({reason})");
            None
        }
        Err(err) => panic!("falha ao inicializar o backend Vulkan: {err}"),
    }
}

// Vetor pseudoaleatório determinístico em `[-scale, scale]`.
fn pseudo(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut estado = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    (0..n)
        .map(|_| {
            estado = estado
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((estado >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
            x * scale
        })
        .collect()
}

// Lê um tensor F32 do plano após o commit.
fn ler(plan: &mut dyn DevicePlan, id: DeviceTensorId, len: usize) -> Vec<f32> {
    let mut buf = Tensor::zeros_f32(Shape::new(vec![len])).expect("buf");
    plan.read_output(id, &mut buf).expect("ler");
    buf.as_f32().expect("F32").to_vec()
}

// Compara dois vetores bit a bit e devolve a maior diferença absoluta.
fn assert_bits(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: tamanho");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}[{index}]: {a} ({:08x}) vs {e} ({:08x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

// Executa `plan.mat_vec` no plano e devolve a saída F32.
fn mat_vec_plano(gpu: &VulkanBackend, weight: &Tensor, input: &[f32], rows: usize) -> Vec<f32> {
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = device_forward::alloc(&mut *plan, &[input.len()]).expect("alloc entrada");
    device_forward::upload_f32(&mut *plan, input_id, &[input.len()], input).expect("upload");
    let out_id = device_forward::alloc(&mut *plan, &[rows]).expect("alloc saída");
    plan.mat_vec(weight, input_id, out_id)
        .expect("mat_vec plano");
    plan.request_readback(out_id).expect("rb");
    plan.commit().expect("commit");
    ler(&mut *plan, out_id, rows)
}

// Peso Q8_0 `[32, 32]` cuja linha j tem quant 1 na coluna j e 0 nas demais
// (escala 1.0): o produto devolve `q_j * d_a` de cada bloco da ativação.
fn peso_identidade_q8() -> Tensor {
    let mut dados = vec![0u8; 32 * 34];
    for row in 0..32 {
        let base = row * 34;
        dados[base] = 0x00;
        dados[base + 1] = 0x3c; // F16 1.0
        dados[base + 2 + row] = 1;
    }
    Tensor::from_quantized(DType::Q8_0, Shape::new(vec![32, 32]), dados).expect("peso Q8_0")
}

#[test]
fn quantize_q8_0_do_plano_bate_com_cpu_em_blocos_com_empate() {
    let Some(gpu) = vulkan_or_skip() else {
        return;
    };
    let peso = peso_identidade_q8();
    let mut estado = 0x1234_5678_9abc_def0u64;
    let mut rand = move || {
        estado = estado
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((estado >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
    };
    // Blocos pseudoaleatórios com várias escalas, mais casos que forçam
    // empates em `v * inverse` e o bloco real que motivou o teste: o driver
    // dobrava `lob_div(max_abs, 127.0)` em multiplicação pelo recíproco e
    // errava o empate de 4,5 por 1 ULP (o shader agora recebe 127.0 por
    // parâmetro).
    let mut casos: Vec<Vec<f32>> = Vec::new();
    for caso in 0..120 {
        let escala = [1.0f32, 0.37, 3.25, 1e-3, 12.7][caso % 5];
        let mut bloco: Vec<f32> = (0..32).map(|_| rand() * escala).collect();
        if caso % 7 == 0 {
            bloco[0] = escala;
            bloco[1] = -escala;
            bloco[2] = escala * 0.5;
            bloco[3] = -escala * 0.5;
            bloco[4] = escala * (1.0 / 254.0);
            bloco[5] = escala * (3.0 / 254.0);
        }
        casos.push(bloco);
    }
    let mut empate = vec![0.0f32; 32];
    // max = 0x3f615b04 e valor = 0x3cff856e: max/127 = 0x3be32147 e o
    // produto pelo recíproco fica no empate de 4,5.
    empate[0] = f32::from_bits(0x3f61_5b04);
    empate[18] = f32::from_bits(0x3cff_856e);
    for (i, slot) in empate.iter_mut().enumerate().skip(1) {
        if i != 18 {
            *slot = 0.01 * i as f32;
        }
    }
    casos.push(empate);
    for (indice, bloco) in casos.iter().enumerate() {
        let obtido = mat_vec_plano(&gpu, &peso, bloco, 32);
        let mut bytes = [0u8; 34];
        let mut valores = [0.0f32; 32];
        valores.copy_from_slice(bloco);
        q8_0::quantize_block(&valores, &mut bytes);
        let d_cpu = F16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32();
        let mut cpu_quants = Vec::with_capacity(32);
        for j in 0..32 {
            cpu_quants.push(i8::from_le_bytes([bytes[2 + j]]) as f32 * d_cpu);
        }
        assert_bits(&obtido, &cpu_quants, &format!("bloco {indice}"));
    }
}

#[test]
fn conv_silu_do_plano_bate_com_cpu_bit_a_bit() {
    use super::super::simd;
    let Some(gpu) = vulkan_or_skip() else {
        return;
    };
    let channels = 2048usize;
    let kernel = 4usize;
    let weight = pseudo(channels * kernel, 11, 0.5);
    let x = pseudo(channels, 12, 2.0);
    let history0 = pseudo((kernel - 1) * channels, 13, 2.0);
    let mut esperado = vec![0.0f32; channels];
    for c in 0..channels {
        let mut sum = x[c] * weight[c * kernel + kernel - 1];
        for j in 0..kernel - 1 {
            sum = history0[j * channels + c].mul_add(weight[c * kernel + j], sum);
        }
        esperado[c] = math::lob_div(sum, 1.0 + math::exp(-sum));
    }
    if simd::available() {
        let mut history = history0.clone();
        let mut avx = vec![0.0f32; channels];
        // SAFETY: AVX2 detectado, kernel 4 e canais múltiplos de 8.
        unsafe { simd::conv_silu(&mut history, channels, &weight, &x, &mut avx) };
        assert_bits(&avx, &esperado, "conv avx x escalar");
    }
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let x_id = device_forward::alloc(&mut *plan, &[channels]).expect("alloc");
    device_forward::upload_f32(&mut *plan, x_id, &[channels], &x).expect("upload");
    let hist_id = device_forward::alloc(&mut *plan, &[(kernel - 1) * channels]).expect("alloc");
    device_forward::upload_f32(&mut *plan, hist_id, &[(kernel - 1) * channels], &history0)
        .expect("upload");
    let out_id = device_forward::alloc(&mut *plan, &[channels]).expect("alloc");
    let weight_t =
        Tensor::from_f32(Shape::new(vec![channels * kernel]), weight.clone()).expect("w");
    plan.delta_conv_silu(x_id, &weight_t, hist_id, channels, kernel, out_id)
        .expect("conv");
    plan.request_readback(out_id).expect("rb");
    plan.commit().expect("commit");
    let obtido = ler(&mut *plan, out_id, channels);
    drop(plan);
    assert_bits(&obtido, &esperado, "conv plano x escalar");
}

#[test]
fn gated_norm_do_plano_bate_com_cpu_bit_a_bit() {
    use super::super::simd;
    let Some(gpu) = vulkan_or_skip() else {
        return;
    };
    let heads = 4usize;
    let head_dim = 128usize;
    let n = heads * head_dim;
    let epsilon = 1e-6f32;
    let values = pseudo(n, 51, 2.0);
    let z = pseudo(n, 52, 3.0);
    let weight: Vec<f32> = pseudo(head_dim, 53, 0.4)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    // Réplica da fórmula do shader/AVX2: `(valor * escala) * (gama * sigmoide)`.
    let mut esperado = values.clone();
    for (head, gate) in esperado
        .chunks_exact_mut(head_dim)
        .zip(z.chunks_exact(head_dim))
    {
        let mut lanes = [0.0f32; 8];
        for (lane, acc) in lanes.iter_mut().enumerate() {
            let mut index = lane;
            while index < head_dim {
                *acc = head[index].mul_add(head[index], *acc);
                index += 8;
            }
        }
        let h0 = lanes[0] + lanes[4];
        let h1 = lanes[1] + lanes[5];
        let h2 = lanes[2] + lanes[6];
        let h3 = lanes[3] + lanes[7];
        let sum = (h0 + h2) + (h1 + h3);
        let mean = math::lob_div(sum, head_dim as f32);
        let scale = math::lob_inv_sqrt(mean + epsilon);
        for i in 0..head_dim {
            let g = math::lob_recip(1.0 + math::exp(-gate[i]));
            head[i] = (head[i] * scale) * (weight[i] * g);
        }
    }
    if simd::available() {
        let mut avx = values.clone();
        // SAFETY: AVX2 detectado, head_dim múltiplo de 8.
        unsafe { simd::gated_norm_heads(&mut avx, &z, &weight, head_dim, epsilon) };
        assert_bits(&avx, &esperado, "gated avx x réplica");
    }
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let in_id = device_forward::alloc(&mut *plan, &[n]).expect("alloc");
    device_forward::upload_f32(&mut *plan, in_id, &[n], &values).expect("upload");
    let z_id = device_forward::alloc(&mut *plan, &[n]).expect("alloc");
    device_forward::upload_f32(&mut *plan, z_id, &[n], &z).expect("upload");
    let out_id = device_forward::alloc(&mut *plan, &[n]).expect("alloc");
    let weight_t = Tensor::from_f32(Shape::new(vec![head_dim]), weight.clone()).expect("w");
    plan.gated_norm_heads(in_id, z_id, &weight_t, head_dim, epsilon, out_id)
        .expect("gated");
    plan.request_readback(out_id).expect("rb");
    plan.commit().expect("commit");
    let obtido = ler(&mut *plan, out_id, n);
    drop(plan);
    assert_bits(&obtido, &esperado, "gated plano x réplica");
}

// Atenção selecionada q4_0 com as dimensões reais do Qwen4 (16 cabeças,
// 2 KV, head_dim 256) contra o caminho AVX2 do CPU, com 2, 3 e 17 células.
#[test]
fn atencao_selecionada_q4_0_bate_com_cpu_bit_a_bit() {
    use super::super::simd;
    use lobster_core_quant::q4_0;
    let Some(gpu) = vulkan_or_skip() else {
        return;
    };
    let n_heads = 16usize;
    let n_kv = 2usize;
    let head_dim = 256usize;
    let capacity = 128usize;
    let row_bytes = (head_dim / 32) * 18;
    for n_cells in [2usize, 3, 17] {
        let cells: Vec<usize> = (0..n_cells).collect();
        let mut keys_bytes = vec![0u8; n_kv * capacity * row_bytes];
        let mut values_bytes = vec![0u8; n_kv * capacity * row_bytes];
        for kv in 0..n_kv {
            for pos in 0..n_cells {
                let offset = (kv * capacity + pos) * row_bytes;
                let k = pseudo(head_dim, 1000 + (kv * 128 + pos) as u64, 2.5);
                let v = pseudo(head_dim, 5000 + (kv * 128 + pos) as u64, 2.5);
                q4_0::quantize_row(&k, &mut keys_bytes[offset..offset + row_bytes]).expect("q k");
                q4_0::quantize_row(&v, &mut values_bytes[offset..offset + row_bytes]).expect("q v");
            }
        }
        let query = pseudo(n_heads * head_dim, 77, 2.0);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut keys_f32 = vec![0.0f32; n_kv * n_cells * head_dim];
        let mut values_f32 = vec![0.0f32; n_kv * n_cells * head_dim];
        for kv in 0..n_kv {
            for pos in 0..n_cells {
                let src = (kv * capacity + pos) * row_bytes;
                let dst = (kv * n_cells + pos) * head_dim;
                q4_0::dequantize_row(
                    &keys_bytes[src..src + row_bytes],
                    &mut keys_f32[dst..dst + head_dim],
                )
                .expect("dq k");
                q4_0::dequantize_row(
                    &values_bytes[src..src + row_bytes],
                    &mut values_f32[dst..dst + head_dim],
                )
                .expect("dq v");
            }
        }
        let mut esperado = vec![0.0f32; n_heads * head_dim];
        let mut scores = vec![0.0f32; n_cells];
        if simd::available() {
            // SAFETY: AVX2 detectado, head_dim múltiplo de 8 e células válidas.
            unsafe {
                simd::selected_attention(
                    &query,
                    &keys_f32,
                    &values_f32,
                    &cells,
                    n_heads,
                    n_kv,
                    head_dim,
                    n_cells,
                    scale,
                    &mut scores,
                    &mut esperado,
                );
            }
        } else {
            continue;
        }
        let mut plan = gpu
            .begin_device_plan()
            .expect("plano")
            .expect("vulkan oferece plano");
        let q_id = device_forward::alloc(&mut *plan, &[n_heads, head_dim]).expect("alloc");
        device_forward::upload_f32(&mut *plan, q_id, &[n_heads, head_dim], &query).expect("upload");
        let shape = Shape::new(vec![n_kv, capacity, head_dim]);
        let keys_t = Tensor::from_quantized(DType::Q4_0, shape.clone(), keys_bytes).expect("k");
        let values_t = Tensor::from_quantized(DType::Q4_0, shape, values_bytes).expect("v");
        let index_dim = 8usize;
        let kpool = 4usize;
        let raw = vec![0.0f32; capacity * index_dim];
        let pooled = vec![0.0f32; capacity.div_ceil(kpool) * index_dim];
        let (keys_id, values_id, _, _) = plan
            .attach_qsa_state(
                700 + n_cells as u64,
                0,
                &keys_t,
                &values_t,
                &raw,
                &pooled,
                index_dim,
                kpool,
                capacity,
                true,
            )
            .expect("attach");
        let cells_id = device_forward::alloc(&mut *plan, &[n_cells]).expect("alloc");
        let mut cell_bytes = Vec::with_capacity(n_cells * 4);
        for &cell in &cells {
            cell_bytes.extend_from_slice(&(cell as u32).to_le_bytes());
        }
        plan.upload_region_bytes(cells_id, 0, &cell_bytes)
            .expect("cells");
        let out_id = device_forward::alloc(&mut *plan, &[n_heads * head_dim]).expect("alloc");
        plan.attention_selected_q4_0(
            q_id, keys_id, values_id, cells_id, n_heads, n_kv, head_dim, capacity, scale, out_id,
        )
        .expect("attention");
        plan.request_readback(out_id).expect("rb");
        plan.commit().expect("commit");
        let obtido = ler(&mut *plan, out_id, n_heads * head_dim);
        drop(plan);
        assert_bits(&obtido, &esperado, &format!("atenção {n_cells} células"));
    }
}
