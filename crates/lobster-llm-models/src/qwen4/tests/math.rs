//! Testes das operações escalares do Qwen4.

use crate::qwen4::math::{
    grouped_rms_norm, rms_norm_heads_in_place, rms_norm_into, rope_imrope, rope_neox, sigmoid,
    silu, softmax_in_place,
};

#[test]
fn rms_norm_bate_com_formula_manual() {
    let input = [3.0f32, 4.0];
    let weight = [1.0f32, 2.0];
    let mut out = [0.0f32; 2];
    rms_norm_into(&input, &weight, 0.0, &mut out);
    // mean(x^2) = 12.5; scale = 1/sqrt(12.5).
    let scale = 1.0 / 12.5f32.sqrt();
    assert!((out[0] - 3.0 * scale).abs() < 1e-6);
    assert!((out[1] - 4.0 * scale * 2.0).abs() < 1e-6);
}

#[test]
fn rms_norm_agrupada_normaliza_cada_fluxo() {
    // Dois fluxos com escalas diferentes: a saída de cada fluxo é independente.
    let residual = [1.0f32, 1.0, 10.0, 10.0];
    let weight = [1.0f32, 1.0, 2.0, 2.0];
    let mut out = [0.0f32; 4];
    grouped_rms_norm(&residual, &weight, 2, 0.0, &mut out);
    assert!((out[0] - 1.0).abs() < 1e-6);
    assert!((out[1] - 1.0).abs() < 1e-6);
    assert!((out[2] - 2.0).abs() < 1e-6);
    assert!((out[3] - 2.0).abs() < 1e-6);
}

#[test]
fn sigmoide_e_silu_em_pontos_conhecidos() {
    assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
    assert!(sigmoid(100.0) > 0.999_999);
    assert!(sigmoid(-100.0) < 1e-6);
    let expected = 1.0 / (1.0 + (-1.5f32).exp());
    assert!((sigmoid(1.5) - expected).abs() < 1e-7);
    assert!((silu(1.5) - 1.5 * expected).abs() < 1e-7);
    assert_eq!(silu(0.0), 0.0);
}

#[test]
fn softmax_e_rms_por_cabeca_basicos() {
    let mut values = [1.0f32, 1.0, 1.0];
    softmax_in_place(&mut values);
    for value in values {
        assert!((value - 1.0 / 3.0).abs() < 1e-6);
    }
    let mut heads = [3.0f32, 4.0, 1.0, 1.0];
    rms_norm_heads_in_place(&mut heads, 2, &[1.0, 2.0], 0.0);
    let scale = 1.0 / 12.5f32.sqrt();
    assert!((heads[0] - 3.0 * scale).abs() < 1e-6);
    assert!((heads[1] - 4.0 * scale * 2.0).abs() < 1e-6);
    // Segunda cabeça: média 1, escala 1 e gama [1, 2].
    assert!((heads[2] - 1.0).abs() < 1e-6);
    assert!((heads[3] - 2.0).abs() < 1e-6);
}

#[test]
fn imrope_com_posicoes_iguais_equivale_a_neox() {
    let values = [0.3f32, -0.7, 1.1, 0.2, -0.5, 0.9, -0.1, 0.4];
    let mut neox = values.to_vec();
    let mut imrope = values.to_vec();
    rope_neox(&mut neox, 8, 4, 7, 10_000.0);
    rope_imrope(&mut imrope, 8, 4, [2, 0, 0, 0], [7; 4], 10_000.0);
    for (a, b) in neox.iter().zip(&imrope) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
}

#[test]
fn imrope_escolhe_eixo_por_secao() {
    let theta = 10_000.0f32;
    // rope_dim=4, half=2, seções [2,0,0,0]: o par 0 usa t (ângulo 1) e o
    // par 1 cai no eixo e (ângulo 4 * theta^(-1/2)).
    let mut values = [1.0f32, 1.0, 0.0, 0.0];
    rope_imrope(&mut values, 4, 4, [2, 0, 0, 0], [1, 2, 3, 4], theta);
    let theta_scale = theta.powf(-2.0 / 4.0);
    let (s0, c0) = 1.0f32.sin_cos();
    let (s1, c1) = (4.0 * theta_scale).sin_cos();
    let expected = [c0, c1, s0, s1];
    for (actual, expected) in values.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
    }
}

#[test]
fn lob_div_e_lob_recip_reproduzem_o_ieee() {
    use crate::qwen4::math::{lob_div, lob_recip};
    let mut estado = 0x243f_6a88_85a3_08d3u64;
    let mut rand = move || {
        estado = estado
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (estado >> 40) as f32 / (1u64 << 24) as f32
    };
    for _ in 0..200_000 {
        let a = rand() * 10.0;
        let x = rand() * 100.0 + 1e-6;
        assert_eq!(
            lob_div(a, 127.0).to_bits(),
            (a / 127.0).to_bits(),
            "div {a}"
        );
        assert_eq!(lob_recip(x).to_bits(), (1.0 / x).to_bits(), "recip {x}");
    }
}
