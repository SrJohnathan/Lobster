//! Testes de rejeição de cabeçalho, metadados e alinhamento inválidos.

mod common;

use common::{ModelBuilder, push_string, push_u32, write_temp};
use lobster_llm_gguf::{GgufError, GgufFile};

/// Abre os bytes como arquivo temporário e exige que o parsing falhe.
fn open_err(bytes: &[u8]) -> GgufError {
    let file = write_temp(bytes);
    match GgufFile::open(file.path()) {
        Ok(_) => panic!("arquivo malformado foi aceito"),
        Err(err) => err,
    }
}

/// Monta apenas o cabeçalho GGUF com as contagens informadas.
fn header(version: u32, n_tensors: u64, n_kv: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    push_u32(&mut out, version);
    out.extend_from_slice(&n_tensors.to_le_bytes());
    out.extend_from_slice(&n_kv.to_le_bytes());
    out
}

#[test]
fn magic_invalida() {
    let mut bytes = ModelBuilder::new().build();
    bytes[..4].copy_from_slice(b"NOPE");
    let err = open_err(&bytes);
    assert!(matches!(err, GgufError::InvalidMagic(magic) if &magic == b"NOPE"));
}

#[test]
fn versoes_nao_suportadas() {
    for version in [0u32, 1, 4, u32::MAX] {
        let mut bytes = ModelBuilder::new().build();
        bytes[4..8].copy_from_slice(&version.to_le_bytes());
        assert!(
            matches!(open_err(&bytes), GgufError::UnsupportedVersion(v) if v == version),
            "versão {version} deveria falhar"
        );
    }
}

#[test]
fn arquivo_vazio_retorna_erro_controlado() {
    assert!(matches!(
        open_err(&[]),
        GgufError::UnexpectedEof {
            offset: 0,
            needed: 4
        }
    ));
}

#[test]
fn qualquer_truncamento_retorna_erro() {
    let valid = ModelBuilder::new()
        .meta_str("general.name", "x")
        .tensor("w", &[4], 0, &[0u8; 16])
        .build();
    let full = write_temp(&valid);
    assert!(GgufFile::open(full.path()).is_ok());

    for len in 0..valid.len() {
        let file = write_temp(&valid[..len]);
        assert!(
            GgufFile::open(file.path()).is_err(),
            "truncamento em {len} bytes foi aceito"
        );
    }
}

#[test]
fn contagens_gigantes_sao_limitadas() {
    assert!(matches!(
        open_err(&header(3, u64::MAX, 0)),
        GgufError::LimitExceeded { .. }
    ));
    assert!(matches!(
        open_err(&header(3, 0, 1_000_001)),
        GgufError::LimitExceeded { .. }
    ));
}

#[test]
fn tipo_de_metadado_invalido() {
    let mut bytes = header(3, 0, 1);
    push_string(&mut bytes, "chave");
    push_u32(&mut bytes, 13);
    assert!(matches!(
        open_err(&bytes),
        GgufError::InvalidMetadataType(13)
    ));
}

#[test]
fn tipo_de_array_invalido() {
    for element_type in [9u32, 99] {
        let mut bytes = header(3, 0, 1);
        push_string(&mut bytes, "chave");
        push_u32(&mut bytes, 9);
        push_u32(&mut bytes, element_type);
        bytes.extend_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            open_err(&bytes),
            GgufError::InvalidArrayType(id) if id == element_type
        ));
    }
}

#[test]
fn string_com_utf8_invalido() {
    let mut bytes = header(3, 0, 1);
    push_string(&mut bytes, "chave");
    push_u32(&mut bytes, 8);
    bytes.extend_from_slice(&2u64.to_le_bytes());
    bytes.extend_from_slice(&[0xFF, 0xFE]);
    assert!(matches!(open_err(&bytes), GgufError::InvalidUtf8 { .. }));
}

#[test]
fn string_com_comprimento_gigante_nao_aloca() {
    let mut bytes = header(3, 0, 1);
    push_string(&mut bytes, "chave");
    push_u32(&mut bytes, 8);
    bytes.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(open_err(&bytes), GgufError::UnexpectedEof { .. }));
}

#[test]
fn array_com_contagem_gigante_ou_truncado() {
    let mut bytes = header(3, 0, 1);
    push_string(&mut bytes, "chave");
    push_u32(&mut bytes, 9);
    push_u32(&mut bytes, 4);
    bytes.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(open_err(&bytes), GgufError::LimitExceeded { .. }));

    let mut truncated = header(3, 0, 1);
    push_string(&mut truncated, "chave");
    push_u32(&mut truncated, 9);
    push_u32(&mut truncated, 4);
    truncated.extend_from_slice(&1000u64.to_le_bytes());
    assert!(matches!(
        open_err(&truncated),
        GgufError::UnexpectedEof { .. }
    ));
}

#[test]
fn chave_vazia_com_nul_ou_duplicada() {
    let mut empty = header(3, 0, 1);
    push_string(&mut empty, "");
    push_u32(&mut empty, 4);
    push_u32(&mut empty, 1);
    assert!(matches!(open_err(&empty), GgufError::InvalidKey(_)));

    let mut with_nul = header(3, 0, 1);
    push_string(&mut with_nul, "a\0b");
    push_u32(&mut with_nul, 4);
    push_u32(&mut with_nul, 1);
    assert!(matches!(open_err(&with_nul), GgufError::InvalidKey(_)));

    let duplicated = ModelBuilder::new()
        .meta_u32("mesma", 1)
        .meta_u32("mesma", 2)
        .build();
    assert!(matches!(
        open_err(&duplicated),
        GgufError::DuplicateKey(key) if key == "mesma"
    ));
}

#[test]
fn alinhamento_invalido() {
    for value in [0u32, 3, 48] {
        let bytes = ModelBuilder::new()
            .meta_u32("general.alignment", value)
            .build();
        assert!(matches!(
            open_err(&bytes),
            GgufError::InvalidAlignment(got) if got == u64::from(value)
        ));
    }

    let wrong_type = ModelBuilder::new()
        .meta_str("general.alignment", "32")
        .build();
    assert!(matches!(
        open_err(&wrong_type),
        GgufError::InvalidAlignmentType
    ));
}

#[test]
fn lixo_aleatorio_e_rejeitado() {
    let err = open_err(b"isto definitivamente nao e um arquivo gguf");
    assert!(matches!(err, GgufError::InvalidMagic(_)));
}
