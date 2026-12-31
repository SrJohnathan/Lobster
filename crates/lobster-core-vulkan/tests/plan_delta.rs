//! Testes das operações da delta net no plano Vulkan (F2 de
//! `docs/qwen4-moe.md`): conv, L2 norm, portões, recorrência, norma com gate
//! e persistência do estado entre planos.

mod common;

use common::{assert_close, backend_or_skip, t32, values};
use lobster_core_backend::Backend;
use lobster_core_tensor::{DType, Shape, Tensor};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[test]
fn plano_delta_ops_batem_com_referencia() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let channels = 16usize;
    let kernel = 4usize;
    let heads = 2usize;
    let head_dim = 8usize;
    let n_v_heads = 2usize;
    let n_k_heads = 1usize;
    let epsilon = 1e-5f32;

    let input = values(0x101, channels);
    let conv_weight = values(0x202, channels * kernel);
    let history0 = values(0x303, (kernel - 1) * channels);
    let l2_input = values(0x404, heads * head_dim);
    let z = values(0x405, heads * head_dim);
    let norm_weight = values(0x505, head_dim);
    let raw = values(0x606, 2 * n_v_heads);
    let dt = values(0x707, n_v_heads);
    let ssm_a = values(0x808, n_v_heads);
    let state0 = values(0x909, n_v_heads * head_dim * head_dim);
    let q = values(0xa0a, n_k_heads * head_dim);
    let k = values(0xb0b, n_k_heads * head_dim);
    let v = values(0xc0c, n_v_heads * head_dim);

    // Referências escalares.
    let mut history_ref = history0.clone();
    let mut conv_ref = vec![0.0f32; channels];
    for c in 0..channels {
        let mut sum = 0.0f32;
        for j in 0..kernel - 1 {
            sum += history_ref[j * channels + c] * conv_weight[c * kernel + j];
        }
        sum += input[c] * conv_weight[c * kernel + kernel - 1];
        conv_ref[c] = silu(sum);
    }
    let rows = kernel - 1;
    if rows > 1 {
        history_ref.copy_within(channels..rows * channels, 0);
    }
    history_ref[(rows - 1) * channels..].copy_from_slice(&input);

    let mut l2_ref = l2_input.clone();
    for head in 0..heads {
        let base = head * head_dim;
        let sum: f32 = l2_ref[base..base + head_dim].iter().map(|x| x * x).sum();
        let scale = (sum + epsilon).sqrt().recip();
        for x in &mut l2_ref[base..base + head_dim] {
            *x *= scale;
        }
    }

    let mut beta_ref = vec![0.0f32; n_v_heads];
    let mut gate_ref = vec![0.0f32; n_v_heads];
    for h in 0..n_v_heads {
        beta_ref[h] = sigmoid(raw[h]);
        let x = raw[n_v_heads + h] + dt[h];
        let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
        gate_ref[h] = softplus * ssm_a[h];
    }

    // Recorrência: referência escalar (estado transposto M[j * hd + i]).
    let mut state_ref = state0.clone();
    let mut rec_ref = vec![0.0f32; n_v_heads * head_dim];
    let matrix = head_dim * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    for head in 0..n_v_heads {
        let source = (head % n_k_heads) * head_dim;
        let decay = gate_ref[head].exp();
        let cell = &mut state_ref[head * matrix..(head + 1) * matrix];
        for value in cell.iter_mut() {
            *value *= decay;
        }
        for j in 0..head_dim {
            let row = &mut cell[j * head_dim..(j + 1) * head_dim];
            let projection: f32 = row
                .iter()
                .zip(&k[source..source + head_dim])
                .map(|(a, b)| a * b)
                .sum();
            let delta = (v[head * head_dim + j] - projection) * beta_ref[head];
            for (value, &ki) in row.iter_mut().zip(&k[source..source + head_dim]) {
                *value += delta * ki;
            }
            let read: f32 = row
                .iter()
                .zip(&q[source..source + head_dim])
                .map(|(a, b)| a * b)
                .sum();
            rec_ref[head * head_dim + j] = read * scale;
        }
    }

    let mut gated_ref = vec![0.0f32; heads * head_dim];
    for head in 0..heads {
        let base = head * head_dim;
        let mean: f32 = rec_ref[base..base + head_dim]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            / head_dim as f32;
        let s = (mean + epsilon).sqrt().recip();
        for i in 0..head_dim {
            gated_ref[base + i] = rec_ref[base + i] * s * norm_weight[i] * sigmoid(z[base + i]);
        }
    }

    let mut plan = vulkan
        .begin_device_plan()
        .expect("plano")
        .expect("vulkan oferece plano");
    let input_id = plan
        .alloc(Shape::new(vec![channels]), DType::F32)
        .expect("alloc");
    plan.upload(input_id, &t32(&[channels], &input))
        .expect("upload");
    let history_id = plan
        .alloc(Shape::new(vec![(kernel - 1) * channels]), DType::F32)
        .expect("alloc");
    plan.upload(history_id, &t32(&[(kernel - 1) * channels], &history0))
        .expect("upload");
    let conv_id = plan
        .alloc(Shape::new(vec![channels]), DType::F32)
        .expect("alloc");
    plan.delta_conv_silu(
        input_id,
        &t32(&[channels * kernel], &conv_weight),
        history_id,
        channels,
        kernel,
        conv_id,
    )
    .expect("delta_conv_silu");
    let l2_id = plan
        .alloc(Shape::new(vec![heads * head_dim]), DType::F32)
        .expect("alloc");
    plan.upload(l2_id, &t32(&[heads * head_dim], &l2_input))
        .expect("upload");
    plan.l2_norm_heads(l2_id, heads, head_dim, epsilon)
        .expect("l2_norm_heads");
    let raw_id = plan
        .alloc(Shape::new(vec![2 * n_v_heads]), DType::F32)
        .expect("alloc");
    plan.upload(raw_id, &t32(&[2 * n_v_heads], &raw))
        .expect("upload");
    let beta_id = plan
        .alloc(Shape::new(vec![n_v_heads]), DType::F32)
        .expect("alloc");
    let gate_id = plan
        .alloc(Shape::new(vec![n_v_heads]), DType::F32)
        .expect("alloc");
    plan.delta_gates(
        raw_id,
        &t32(&[n_v_heads], &dt),
        &t32(&[n_v_heads], &ssm_a),
        beta_id,
        gate_id,
    )
    .expect("delta_gates");
    let state_id = plan
        .alloc(
            Shape::new(vec![n_v_heads * head_dim * head_dim]),
            DType::F32,
        )
        .expect("alloc");
    plan.upload(state_id, &t32(&[n_v_heads * head_dim * head_dim], &state0))
        .expect("upload");
    let q_id = plan
        .alloc(Shape::new(vec![n_k_heads * head_dim]), DType::F32)
        .expect("alloc");
    plan.upload(q_id, &t32(&[n_k_heads * head_dim], &q))
        .expect("upload");
    let k_id = plan
        .alloc(Shape::new(vec![n_k_heads * head_dim]), DType::F32)
        .expect("alloc");
    plan.upload(k_id, &t32(&[n_k_heads * head_dim], &k))
        .expect("upload");
    let v_id = plan
        .alloc(Shape::new(vec![n_v_heads * head_dim]), DType::F32)
        .expect("alloc");
    plan.upload(v_id, &t32(&[n_v_heads * head_dim], &v))
        .expect("upload");
    let rec_id = plan
        .alloc(Shape::new(vec![n_v_heads * head_dim]), DType::F32)
        .expect("alloc");
    plan.delta_recurrence(
        state_id, q_id, k_id, v_id, gate_id, beta_id, n_k_heads, head_dim, rec_id,
    )
    .expect("delta_recurrence");
    let gated_id = plan
        .alloc(Shape::new(vec![heads * head_dim]), DType::F32)
        .expect("alloc");
    let z_id = plan
        .alloc(Shape::new(vec![heads * head_dim]), DType::F32)
        .expect("alloc");
    plan.upload(z_id, &t32(&[heads * head_dim], &z))
        .expect("upload");
    plan.gated_norm_heads(
        rec_id,
        z_id,
        &t32(&[head_dim], &norm_weight),
        head_dim,
        epsilon,
        gated_id,
    )
    .expect("gated_norm_heads");
    for id in [
        conv_id, history_id, beta_id, gate_id, rec_id, state_id, gated_id,
    ] {
        plan.request_readback(id).expect("readback");
    }
    plan.commit().expect("commit");

    let mut out = Tensor::zeros_f32(Shape::new(vec![channels])).expect("saída");
    plan.read_output(conv_id, &mut out).expect("ler conv");
    assert_close(out.as_f32().unwrap(), &conv_ref, 1e-5);
    let mut out = Tensor::zeros_f32(Shape::new(vec![(kernel - 1) * channels])).expect("saída");
    plan.read_output(history_id, &mut out)
        .expect("ler histórico");
    assert_close(out.as_f32().unwrap(), &history_ref, 1e-6);
    let mut out = Tensor::zeros_f32(Shape::new(vec![n_v_heads])).expect("saída");
    plan.read_output(beta_id, &mut out).expect("ler beta");
    assert_close(out.as_f32().unwrap(), &beta_ref, 1e-5);
    let mut out = Tensor::zeros_f32(Shape::new(vec![n_v_heads])).expect("saída");
    plan.read_output(gate_id, &mut out).expect("ler gate");
    assert_close(out.as_f32().unwrap(), &gate_ref, 1e-5);
    let mut out = Tensor::zeros_f32(Shape::new(vec![n_v_heads * head_dim])).expect("saída");
    plan.read_output(rec_id, &mut out).expect("ler rec");
    assert_close(out.as_f32().unwrap(), &rec_ref, 1e-4);
    let mut out =
        Tensor::zeros_f32(Shape::new(vec![n_v_heads * head_dim * head_dim])).expect("saída");
    plan.read_output(state_id, &mut out).expect("ler estado");
    assert_close(out.as_f32().unwrap(), &state_ref, 1e-4);
    let mut out = Tensor::zeros_f32(Shape::new(vec![heads * head_dim])).expect("saída");
    plan.read_output(gated_id, &mut out).expect("ler gated");
    assert_close(out.as_f32().unwrap(), &gated_ref, 1e-4);
}

#[test]
fn estado_delta_persiste_entre_planos() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let head_dim = 8usize;
    let n_v_heads = 2usize;
    let n_k_heads = 1usize;
    let state_len = n_v_heads * head_dim * head_dim;
    let q = values(0xd0d, n_k_heads * head_dim);
    let k = values(0xe0e, n_k_heads * head_dim);
    let v = values(0xf0f, n_v_heads * head_dim);
    let gate = values(0x111, n_v_heads);
    let beta = values(0x222, n_v_heads)
        .iter()
        .map(|x| sigmoid(*x))
        .collect::<Vec<_>>();

    let run = |upload: bool, state_host: &[f32]| -> Vec<f32> {
        let mut plan = vulkan
            .begin_device_plan()
            .expect("plano")
            .expect("vulkan oferece plano");
        let (_, state_id) = plan
            .attach_delta_state(77, 3, &[0.5f32, 0.25], state_host, upload)
            .expect("attach_delta_state");
        let q_id = plan
            .alloc(Shape::new(vec![n_k_heads * head_dim]), DType::F32)
            .expect("alloc");
        plan.upload(q_id, &t32(&[n_k_heads * head_dim], &q))
            .expect("upload");
        let k_id = plan
            .alloc(Shape::new(vec![n_k_heads * head_dim]), DType::F32)
            .expect("alloc");
        plan.upload(k_id, &t32(&[n_k_heads * head_dim], &k))
            .expect("upload");
        let v_id = plan
            .alloc(Shape::new(vec![n_v_heads * head_dim]), DType::F32)
            .expect("alloc");
        plan.upload(v_id, &t32(&[n_v_heads * head_dim], &v))
            .expect("upload");
        let gate_id = plan
            .alloc(Shape::new(vec![n_v_heads]), DType::F32)
            .expect("alloc");
        plan.upload(gate_id, &t32(&[n_v_heads], &gate))
            .expect("upload");
        let beta_id = plan
            .alloc(Shape::new(vec![n_v_heads]), DType::F32)
            .expect("alloc");
        plan.upload(beta_id, &t32(&[n_v_heads], &beta))
            .expect("upload");
        let out_id = plan
            .alloc(Shape::new(vec![n_v_heads * head_dim]), DType::F32)
            .expect("alloc");
        plan.delta_recurrence(
            state_id, q_id, k_id, v_id, gate_id, beta_id, n_k_heads, head_dim, out_id,
        )
        .expect("delta_recurrence");
        plan.request_readback(out_id).expect("readback");
        plan.commit().expect("commit");
        let mut out = Tensor::zeros_f32(Shape::new(vec![n_v_heads * head_dim])).expect("saída");
        plan.read_output(out_id, &mut out).expect("ler");
        out.as_f32().unwrap().to_vec()
    };

    // Referência: dois passos escalares a partir do estado zerado.
    let mut state = vec![0.0f32; state_len];
    let mut esperado = Vec::new();
    for _ in 0..2 {
        let mut out = vec![0.0f32; n_v_heads * head_dim];
        let matrix = head_dim * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for head in 0..n_v_heads {
            let source = (head % n_k_heads) * head_dim;
            let decay = gate[head].exp();
            let cell = &mut state[head * matrix..(head + 1) * matrix];
            for value in cell.iter_mut() {
                *value *= decay;
            }
            for j in 0..head_dim {
                let row = &mut cell[j * head_dim..(j + 1) * head_dim];
                let projection: f32 = row
                    .iter()
                    .zip(&k[source..source + head_dim])
                    .map(|(a, b)| a * b)
                    .sum();
                let delta = (v[head * head_dim + j] - projection) * beta[head];
                for (value, &ki) in row.iter_mut().zip(&k[source..source + head_dim]) {
                    *value += delta * ki;
                }
                let read: f32 = row
                    .iter()
                    .zip(&q[source..source + head_dim])
                    .map(|(a, b)| a * b)
                    .sum();
                out[head * head_dim + j] = read * scale;
            }
        }
        esperado.extend_from_slice(&out);
    }

    let zeros = vec![0.0f32; state_len];
    let passo1 = run(true, &zeros);
    // Segundo plano sem upload: o estado persistente continua no dispositivo.
    let passo2 = run(false, &zeros);
    let mut obtido = passo1.clone();
    obtido.extend_from_slice(&passo2);
    assert_close(&obtido, &esperado, 1e-4);
    // Upload verdadeiro sobrescreve o estado persistente de volta ao zero.
    let passo1_de_novo = run(true, &zeros);
    assert_close(&passo1_de_novo, &passo1, 1e-6);
}
