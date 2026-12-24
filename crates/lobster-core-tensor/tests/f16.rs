//! Testes da conversão F32 <-> F16.

use lobster_core_tensor::F16;

#[test]
fn valores_exatos_e_basicos() {
    for value in [0.0, 1.0, -1.0, 2.0, 0.5, -0.25, 65504.0] {
        let half = F16::from_f32(value);
        assert_eq!(half.to_f32(), value, "valor {value}");
    }
    assert_eq!(F16::from_f32(-0.0).to_bits(), 0x8000);
    assert_eq!(F16::from_f32(0.0).to_bits(), 0x0000);
    assert_eq!(F16::from_f32(1.0).to_bits(), 0x3C00);
    assert_eq!(F16::from_bits(0x3C00).to_f32(), 1.0);
}

#[test]
fn arredondamento_para_o_mais_proximo_par() {
    // 1 + 2^-11 está exatamente entre 1.0 e o próximo F16 (1 + 2^-10).
    let tie_even = F16::from_f32(1.0 + 2.0f32.powi(-11));
    assert_eq!(tie_even.to_bits(), 0x3C00, "empate com mantida par desce");

    // (1 + 2^-10) + 2^-11 empata com mantida ímpar e sobe.
    let tie_odd = F16::from_f32(1.0 + 3.0 * 2.0f32.powi(-11));
    assert_eq!(tie_odd.to_bits(), 0x3C02, "empate com mantida ímpar sobe");

    // Um pouco acima do meio sobe; um pouco abaixo desce.
    let above = F16::from_f32(1.0 + 2.0f32.powi(-11) + 2.0f32.powi(-20));
    assert_eq!(above.to_bits(), 0x3C01);
    let below = F16::from_f32(1.0 + 2.0f32.powi(-11) - 2.0f32.powi(-20));
    assert_eq!(below.to_bits(), 0x3C00);
}

#[test]
fn subnormais_e_underflow() {
    // Menor subnormal: 2^-24.
    let min_sub = F16::from_f32(2.0f32.powi(-24));
    assert_eq!(min_sub.to_bits(), 0x0001);
    assert_eq!(min_sub.to_f32(), 2.0f32.powi(-24));

    // Maior subnormal: 1023 * 2^-24.
    let max_sub = F16::from_f32(1023.0 * 2.0f32.powi(-24));
    assert_eq!(max_sub.to_bits(), 0x03FF);
    assert_eq!(max_sub.to_f32(), 1023.0 * 2.0f32.powi(-24));

    // Arredonda o maior subnormal para o menor normal.
    let to_normal = F16::from_f32(1023.5 * 2.0f32.powi(-24));
    assert_eq!(to_normal.to_bits(), 0x0400);
    assert_eq!(to_normal.to_f32(), 2.0f32.powi(-14));

    // Abaixo da metade do menor subnormal vira zero com sinal.
    assert_eq!(F16::from_f32(2.0f32.powi(-26)).to_bits(), 0x0000);
    assert_eq!(F16::from_f32(-2.0f32.powi(-26)).to_bits(), 0x8000);
}

#[test]
fn overflow_infinito_e_nan() {
    assert_eq!(F16::from_f32(65536.0).to_bits(), 0x7C00);
    assert_eq!(F16::from_f32(-1.0e10).to_bits(), 0xFC00);
    assert_eq!(F16::from_f32(f32::INFINITY).to_bits(), 0x7C00);
    assert_eq!(F16::from_f32(f32::NEG_INFINITY).to_bits(), 0xFC00);

    let nan = F16::from_f32(f32::NAN);
    assert!(nan.to_f32().is_nan());
    assert_eq!(nan.to_bits() & 0x7C00, 0x7C00);
    assert_ne!(nan.to_bits() & 0x03FF, 0);

    let from_bits = F16::from_bits(0x7E00);
    assert!(from_bits.to_f32().is_nan());
}

#[test]
fn roundtrip_de_f16_para_f32_para_f16() {
    for bits in 0u16..=u16::MAX {
        let half = F16::from_bits(bits);
        let value = half.to_f32();
        if value.is_nan() {
            assert!(F16::from_f32(value).to_f32().is_nan());
        } else {
            assert_eq!(
                F16::from_f32(value).to_bits(),
                bits,
                "bits 0x{bits:04X} não fizeram roundtrip"
            );
        }
    }
}
