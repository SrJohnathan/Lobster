//! Testes de parsing de arquivos GGUF válidos.

mod common;

use common::{ModelBuilder, write_temp};
use lobster_llm_gguf::{GgmlType, GgufFile, MetadataValue};

#[test]
fn le_todos_os_tipos_de_metadado_e_tensores() {
    let embd = vec![7u8; 4 * 2 * 4];
    let q8 = vec![3u8; 34];
    let bytes = ModelBuilder::new()
        .meta_str("general.architecture", "llama")
        .meta_u32("llama.context_length", 4096)
        .meta_str("tokenizer.ggml.tokens", "ignorado")
        .meta_string_array("tokenizer.ggml.vocab", &["a", "b", "<0x80>"])
        .tensor("token_embd.weight", &[4, 2], 0, &embd)
        .tensor("blk.0.q8", &[32], 8, &q8)
        .build();
    let file = write_temp(&bytes);

    let gguf = GgufFile::open(file.path()).expect("arquivo válido deve abrir");
    assert_eq!(gguf.version(), 3);
    assert_eq!(gguf.alignment(), 32);
    assert_eq!(gguf.data_offset() % 32, 0);

    let metadata = gguf.metadata();
    assert_eq!(metadata.len(), 4);
    assert_eq!(metadata.get_str("general.architecture"), Some("llama"));
    assert_eq!(metadata.get_u32("llama.context_length"), Some(4096));
    assert_eq!(
        metadata.get("tokenizer.ggml.tokens"),
        Some(&MetadataValue::String("ignorado".to_owned()))
    );

    let vocab = metadata
        .get("tokenizer.ggml.vocab")
        .and_then(MetadataValue::as_array)
        .expect("array de strings");
    assert_eq!(vocab.len(), 3);
    assert!(!vocab.is_empty());
    assert_eq!(vocab.element_type().as_str(), "string");
    assert_eq!(
        vocab.as_strings().expect("strings"),
        ["a".to_owned(), "b".to_owned(), "<0x80>".to_owned()]
    );

    assert_eq!(gguf.tensors().len(), 2);
    let embd_info = gguf.tensor("token_embd.weight").expect("tensor embd");
    assert_eq!(embd_info.dims(), &[4, 2]);
    assert_eq!(embd_info.ggml_type(), GgmlType::F32);
    assert_eq!(embd_info.element_count(), 8);
    assert_eq!(embd_info.byte_size(), 32);
    assert_eq!(embd_info.offset() % 32, 0);
    assert_eq!(gguf.tensor_data(embd_info).expect("dados"), embd.as_slice());

    let q8_info = gguf.tensor("blk.0.q8").expect("tensor q8");
    assert_eq!(q8_info.ggml_type(), GgmlType::Q8_0);
    assert_eq!(q8_info.element_count(), 32);
    assert_eq!(q8_info.byte_size(), 34);
    assert_eq!(gguf.tensor_data(q8_info).expect("dados"), q8.as_slice());

    assert!(gguf.tensor("nao_existe").is_none());
}

#[test]
fn le_todos_os_escalares_de_metadado() {
    // Monta manualmente todos os tipos escalares para conferir os acessores.
    let mut kv = Vec::new();
    let cases: Vec<(&str, u32, Vec<u8>)> = vec![
        ("u8", 0, vec![200]),
        ("i8", 1, (-5i8).to_le_bytes().to_vec()),
        ("u16", 2, 60000u16.to_le_bytes().to_vec()),
        ("i16", 3, (-1234i16).to_le_bytes().to_vec()),
        ("u32", 4, 42u32.to_le_bytes().to_vec()),
        ("i32", 5, (-7i32).to_le_bytes().to_vec()),
        ("f32", 6, 1.5f32.to_le_bytes().to_vec()),
        ("bool", 7, vec![1]),
        ("u64", 10, (1u64 << 40).to_le_bytes().to_vec()),
        ("i64", 11, (-(1i64 << 40)).to_le_bytes().to_vec()),
        ("f64", 12, 2.5f64.to_le_bytes().to_vec()),
    ];
    for (key, type_id, raw) in &cases {
        common::push_string(&mut kv, key);
        common::push_u32(&mut kv, *type_id);
        kv.extend_from_slice(raw);
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    common::push_u32(&mut bytes, 3);
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&(cases.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&kv);

    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("arquivo válido");
    let m = gguf.metadata();
    assert_eq!(m.get("u8"), Some(&MetadataValue::U8(200)));
    assert_eq!(m.get("i8"), Some(&MetadataValue::I8(-5)));
    assert_eq!(m.get("u16"), Some(&MetadataValue::U16(60000)));
    assert_eq!(m.get("i16"), Some(&MetadataValue::I16(-1234)));
    assert_eq!(m.get("u32"), Some(&MetadataValue::U32(42)));
    assert_eq!(m.get("i32"), Some(&MetadataValue::I32(-7)));
    assert_eq!(m.get("f32"), Some(&MetadataValue::F32(1.5)));
    assert_eq!(m.get("bool"), Some(&MetadataValue::Bool(true)));
    assert_eq!(m.get("u64"), Some(&MetadataValue::U64(1 << 40)));
    assert_eq!(m.get("i64"), Some(&MetadataValue::I64(-(1 << 40))));
    assert_eq!(m.get("f64"), Some(&MetadataValue::F64(2.5)));
    assert_eq!(m.get_bool("bool"), Some(true));
    assert_eq!(m.get_str("u8"), None);
    assert_eq!(m.get("u8").map(MetadataValue::type_name), Some("uint8"));
}

#[test]
fn alinhamento_personalizado_de_64_bytes() {
    let payload = vec![1u8; 16];
    let bytes = ModelBuilder::new()
        .alignment(64)
        .tensor("w", &[4], 0, &payload)
        .build();
    let file = write_temp(&bytes);

    let gguf = GgufFile::open(file.path()).expect("arquivo válido");
    assert_eq!(gguf.alignment(), 64);
    assert_eq!(gguf.data_offset() % 64, 0);
    let info = gguf.tensor("w").expect("tensor");
    assert_eq!(gguf.tensor_data(info).expect("dados"), payload.as_slice());
}

#[test]
fn versao_2_e_aceita() {
    let bytes = ModelBuilder::new().version(2).build();
    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("v2 deve abrir");
    assert_eq!(gguf.version(), 2);
}

#[test]
fn modelo_sem_tensores_termina_no_fim_do_cabecalho() {
    let bytes = ModelBuilder::new()
        .meta_str("general.name", "vazio")
        .build();
    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("arquivo válido");
    assert!(gguf.tensors().is_empty());
    assert_eq!(gguf.data_offset() as usize, bytes.len());
    assert!(gguf.data().is_empty());
}

#[test]
fn tensor_quantizado_calcula_tamanho_por_bloco() {
    let payload = vec![0u8; 34 * 6];
    let bytes = ModelBuilder::new()
        .tensor("q", &[64, 3], 8, &payload)
        .build();
    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("arquivo válido");
    let info = gguf.tensor("q").expect("tensor");
    assert_eq!(info.element_count(), 192);
    assert_eq!(info.byte_size(), 204);
    assert_eq!(gguf.tensor_data(info).expect("dados").len(), 204);
}

#[test]
fn tensor_sem_dimensoes_explicitas_e_escalar() {
    let payload = 9.0f32.to_le_bytes();
    let bytes = ModelBuilder::new().tensor("s", &[], 0, &payload).build();
    let file = write_temp(&bytes);
    let gguf = GgufFile::open(file.path()).expect("arquivo válido");
    let info = gguf.tensor("s").expect("tensor");
    assert_eq!(info.element_count(), 1);
    assert_eq!(info.byte_size(), 4);
    assert_eq!(gguf.tensor_data(info).expect("dados"), payload.as_slice());
}
