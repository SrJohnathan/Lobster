//! Testes do carregamento GGUF de pilhas de especialistas (tensor 3D).

mod common;

use common::builder::{ModelBuilder, write_temp};
use lobster_core_quant::q8_0;
use lobster_llm_gguf::GgufSet;
use lobster_llm_models::ModelError;
use lobster_llm_models::moe::ExpertStack;

const NAME: &str = "blk.0.ffn_gate_exps.weight";
const ROWS: usize = 32;
const COLS: usize = 64;
const EXPERTS: usize = 2;

// Gera bytes Q8_0 de `EXPERTS` matrizes e os valores esperados (payload cru).
fn make_payload() -> (Vec<u8>, Vec<Vec<f32>>) {
    let mut payload = Vec::new();
    let mut expected = Vec::new();
    for expert in 0..EXPERTS {
        let values: Vec<f32> = (0..ROWS * COLS)
            .map(|i| ((i + expert * 7) % 17) as f32 / 100.0 - 0.08)
            .collect();
        let mut bytes = vec![0u8; ROWS * COLS / q8_0::BLOCK_VALUES * q8_0::BLOCK_BYTES];
        q8_0::quantize_row(&values, &mut bytes).expect("quantizar Q8_0");
        let mut deq = vec![0.0f32; ROWS * COLS];
        q8_0::dequantize_row(&bytes, &mut deq).expect("dequantizar Q8_0");
        payload.extend_from_slice(&bytes);
        expected.push(deq);
    }
    (payload, expected)
}

// Abre um GGUF temporário com o tensor 3D no tipo e dimensões informados.
fn temp_set(
    rows: usize,
    cols: usize,
    ggml_type: i32,
    payload: &[u8],
) -> (tempfile::NamedTempFile, GgufSet) {
    let bytes = ModelBuilder::new()
        .meta_str("general.architecture", "test")
        .tensor(
            NAME,
            &[cols as u64, rows as u64, EXPERTS as u64],
            ggml_type,
            payload,
        )
        .build();
    let file = write_temp(&bytes);
    let set = GgufSet::open(file.path()).expect("abrir GGUF sintético");
    (file, set)
}

#[test]
fn from_gguf_le_especialistas_direto_do_mmap() {
    let (payload, expected) = make_payload();
    let (_file, set) = temp_set(ROWS, COLS, 8, &payload);
    let stack =
        ExpertStack::from_gguf(&set, NAME, [ROWS, COLS], EXPERTS).expect("pilha de especialistas");
    assert_eq!(stack.len(), EXPERTS);
    assert!(!stack.is_empty());
    assert_eq!(stack.shape(), [ROWS, COLS]);
    assert_eq!(stack.dtype(), lobster_core_tensor::DType::Q8_0);
    for (expert, values) in expected.iter().enumerate() {
        let tensor = stack.expert(expert).expect("especialista");
        assert_eq!(tensor.shape().dims(), [ROWS, COLS]);
        assert_eq!(&tensor.to_f32(), values);
    }
    assert!(stack.expert(EXPERTS).is_none());
}

#[test]
fn from_gguf_rejeita_ausente_forma_errada_e_tipo_denso() {
    let (payload, _) = make_payload();
    let (_file, set) = temp_set(ROWS, COLS, 8, &payload);
    assert!(matches!(
        ExpertStack::from_gguf(&set, "blk.0.ffn_up_exps.weight", [ROWS, COLS], EXPERTS),
        Err(ModelError::MissingTensor(_))
    ));
    assert!(matches!(
        ExpertStack::from_gguf(&set, NAME, [COLS, ROWS], EXPERTS),
        Err(ModelError::TensorShapeMismatch { .. })
    ));
    assert!(ExpertStack::from_gguf(&set, NAME, [ROWS, COLS], EXPERTS + 1).is_err());

    let dense_payload = vec![0u8; EXPERTS * ROWS * COLS * 4];
    let (_dense_file, dense_set) = temp_set(ROWS, COLS, 0, &dense_payload);
    assert!(matches!(
        ExpertStack::from_gguf(&dense_set, NAME, [ROWS, COLS], EXPERTS),
        Err(ModelError::InvalidConfig(_))
    ));
}
