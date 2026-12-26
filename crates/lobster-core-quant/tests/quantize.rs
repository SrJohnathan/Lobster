//! Testes de ida e volta e validação das rotinas de quantização.

use lobster_core_quant::{QuantError, q4_0, q4_k, q5_k, q6_k, q8_0};

type DequantFn = fn(&[u8], &mut [f32]) -> Result<(), QuantError>;
type QuantFn = fn(&[f32], &mut [u8]) -> Result<(), QuantError>;

/// Descrição de um formato para os testes genéricos.
struct Format {
    name: &'static str,
    block_values: usize,
    block_bytes: usize,
    max_error_ratio: f32,
    rms_ratio: f32,
    dequantize: DequantFn,
    quantize: QuantFn,
}

impl Format {
    fn dequantize(&self, data: &[u8], output: &mut [f32]) -> Result<(), QuantError> {
        (self.dequantize)(data, output)
    }

    fn quantize(&self, values: &[f32], output: &mut [u8]) -> Result<(), QuantError> {
        (self.quantize)(values, output)
    }
}

fn formats() -> [Format; 5] {
    [
        Format {
            name: "Q8_0",
            block_values: q8_0::BLOCK_VALUES,
            block_bytes: q8_0::BLOCK_BYTES,
            max_error_ratio: 0.01,
            rms_ratio: 0.004,
            dequantize: q8_0::dequantize_row,
            quantize: q8_0::quantize_row,
        },
        Format {
            name: "Q4_0",
            block_values: q4_0::BLOCK_VALUES,
            block_bytes: q4_0::BLOCK_BYTES,
            max_error_ratio: 0.14,
            rms_ratio: 0.05,
            dequantize: q4_0::dequantize_row,
            quantize: q4_0::quantize_row,
        },
        Format {
            name: "Q4_K",
            block_values: q4_k::BLOCK_VALUES,
            block_bytes: q4_k::BLOCK_BYTES,
            max_error_ratio: 0.15,
            rms_ratio: 0.06,
            dequantize: q4_k::dequantize_row,
            quantize: q4_k::quantize_row,
        },
        Format {
            name: "Q5_K",
            block_values: q5_k::BLOCK_VALUES,
            block_bytes: q5_k::BLOCK_BYTES,
            max_error_ratio: 0.1,
            rms_ratio: 0.04,
            dequantize: q5_k::dequantize_row,
            quantize: q5_k::quantize_row,
        },
        Format {
            name: "Q6_K",
            block_values: q6_k::BLOCK_VALUES,
            block_bytes: q6_k::BLOCK_BYTES,
            max_error_ratio: 0.05,
            rms_ratio: 0.02,
            dequantize: q6_k::dequantize_row,
            quantize: q6_k::quantize_row,
        },
    ]
}

/// Gera valores determinísticos no intervalo `[-scale, scale]`.
fn values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
fn tamanhos_de_bloco_correspondem_ao_formato_gguf() {
    for (name, values, bytes) in [
        ("Q8_0", q8_0::BLOCK_VALUES, q8_0::BLOCK_BYTES),
        ("Q4_0", q4_0::BLOCK_VALUES, q4_0::BLOCK_BYTES),
        ("Q4_K", q4_k::BLOCK_VALUES, q4_k::BLOCK_BYTES),
        ("Q5_K", q5_k::BLOCK_VALUES, q5_k::BLOCK_BYTES),
        ("Q6_K", q6_k::BLOCK_VALUES, q6_k::BLOCK_BYTES),
    ] {
        let expected = match name {
            "Q8_0" => (32, 34),
            "Q4_0" => (32, 18),
            "Q4_K" => (256, 144),
            "Q5_K" => (256, 176),
            "Q6_K" => (256, 210),
            other => panic!("formato inesperado: {other}"),
        };
        assert_eq!((values, bytes), expected, "formato {name}");
    }
}

#[test]
fn ida_e_volta_respeita_tolerancia() {
    for format in formats() {
        let count = format.block_values * 3;
        let original = values(0x1234_5678, count, 1.0);
        let mut encoded = vec![0u8; count / format.block_values * format.block_bytes];
        format
            .quantize(&original, &mut encoded)
            .unwrap_or_else(|err| panic!("{}: quantizar falhou: {err}", format.name));
        let mut decoded = vec![0.0f32; count];
        format
            .dequantize(&encoded, &mut decoded)
            .unwrap_or_else(|err| panic!("{}: dequantizar falhou: {err}", format.name));

        let max_abs = original.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        let mut max_error = 0.0f32;
        let mut sum_sq = 0.0f32;
        for (a, b) in original.iter().zip(decoded.iter()) {
            let error = (a - b).abs();
            max_error = max_error.max(error);
            sum_sq += error * error;
        }
        let rms = (sum_sq / count as f32).sqrt();
        assert!(
            max_error <= format.max_error_ratio * max_abs,
            "{}: erro máximo {max_error} > {} (max_abs {max_abs})",
            format.name,
            format.max_error_ratio * max_abs
        );
        assert!(
            rms <= format.rms_ratio * max_abs,
            "{}: RMS {rms} > {}",
            format.name,
            format.rms_ratio * max_abs
        );
    }
}

#[test]
fn vetor_nulo_e_valores_nao_finitos() {
    for format in formats() {
        let count = format.block_values;
        let mut encoded = vec![0u8; format.block_bytes];
        format
            .quantize(&vec![0.0f32; count], &mut encoded)
            .expect("zeros");
        let mut decoded = vec![1.0f32; count];
        format
            .dequantize(&encoded, &mut decoded)
            .expect("dequantizar zeros");
        assert!(
            decoded.iter().all(|value| *value == 0.0),
            "{}: zeros não preservados",
            format.name
        );

        let mut dirty = vec![0.5f32; count];
        dirty[0] = f32::NAN;
        dirty[1] = f32::INFINITY;
        let mut encoded = vec![0u8; format.block_bytes];
        format.quantize(&dirty, &mut encoded).expect("não finitos");
        let mut decoded = vec![0.0f32; count];
        format
            .dequantize(&encoded, &mut decoded)
            .expect("dequantizar não finitos");
        assert!(
            decoded.iter().all(|value| value.is_finite()),
            "{}: valores não finitos vazaram",
            format.name
        );
    }
}

#[test]
fn valores_constantes_positivos_e_negativos() {
    for format in formats() {
        let count = format.block_values;
        for constant in [2.5f32, -3.0] {
            let original = vec![constant; count];
            let mut encoded = vec![0u8; format.block_bytes];
            format
                .quantize(&original, &mut encoded)
                .expect("quantizar constante");
            let mut decoded = vec![0.0f32; count];
            format
                .dequantize(&encoded, &mut decoded)
                .expect("dequantizar constante");
            let max_error = original
                .iter()
                .zip(decoded.iter())
                .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
            assert!(
                max_error <= format.max_error_ratio * constant.abs(),
                "{}: constante {constant} com erro {max_error}",
                format.name
            );
        }
    }
}

#[test]
fn erros_de_tamanho_nas_linhas() {
    for format in formats() {
        let mut output_f32 = vec![0.0f32; format.block_values];
        let err = format.dequantize(&[0u8; 1], &mut output_f32);
        assert!(
            matches!(
                err,
                Err(QuantError::InvalidByteLength {
                    format: reported,
                    block_bytes,
                    actual: 1,
                }) if reported == format.name && block_bytes == format.block_bytes
            ),
            "{}: erro inesperado para bytes inválidos: {err:?}",
            format.name
        );

        let block = vec![0u8; format.block_bytes];
        let err = format.dequantize(&block, &mut output_f32[..1]);
        assert!(
            matches!(err, Err(QuantError::ValueCountMismatch { format: reported, .. }) if reported == format.name),
            "{}: erro inesperado para saída curta: {err:?}",
            format.name
        );

        let mut encoded = vec![0u8; format.block_bytes];
        let err = format.quantize(&[0.0f32; 1], &mut encoded);
        assert!(
            matches!(err, Err(QuantError::InvalidValueLength { format: reported, .. }) if reported == format.name),
            "{}: erro inesperado para valores inválidos: {err:?}",
            format.name
        );

        let err = format.quantize(&vec![0.0f32; format.block_values], &mut encoded[..1]);
        assert!(
            matches!(err, Err(QuantError::ByteCountMismatch { format: reported, .. }) if reported == format.name),
            "{}: erro inesperado para saída curta: {err:?}",
            format.name
        );

        format.quantize(&[], &mut []).expect("vazio é válido");
        format.dequantize(&[], &mut []).expect("vazio é válido");
    }
}

#[test]
fn multiplos_blocos_sao_independentes() {
    for format in formats() {
        let count = format.block_values * 2;
        let mut original = vec![0.0f32; count];
        original[..format.block_values].fill(1.0);
        original[format.block_values..].fill(-0.5);
        let mut encoded = vec![0u8; format.block_bytes * 2];
        format
            .quantize(&original, &mut encoded)
            .expect("quantizar dois blocos");
        let mut decoded = vec![0.0f32; count];
        format
            .dequantize(&encoded, &mut decoded)
            .expect("dequantizar dois blocos");
        assert!(
            decoded[..format.block_values]
                .iter()
                .all(|value| (*value - 1.0).abs() <= format.max_error_ratio),
            "{}: primeiro bloco fora do esperado",
            format.name
        );
        assert!(
            decoded[format.block_values..]
                .iter()
                .all(|value| (*value + 0.5).abs() <= format.max_error_ratio * 0.5),
            "{}: segundo bloco fora do esperado",
            format.name
        );
    }
}
