//! Testes de rejeição de informações de tensor inválidas.

mod common;

use common::{ModelBuilder, write_temp};
use lobster_llm_gguf::{GgufError, GgufFile};

/// Abre os bytes como arquivo temporário e exige que o parsing falhe.
fn open_err(bytes: &[u8]) -> GgufError {
    let file = write_temp(bytes);
    match GgufFile::open(file.path()) {
        Ok(_) => panic!("arquivo malformado foi aceito"),
        Err(err) => err,
    }
}

#[test]
fn nomes_de_tensor_invalidos_ou_duplicados() {
    let duplicated = ModelBuilder::new()
        .tensor_at("w", &[4], 0, 0)
        .tensor_at("w", &[4], 0, 0)
        .data_bytes(&[0u8; 16])
        .build();
    assert!(matches!(
        open_err(&duplicated),
        GgufError::DuplicateTensorName(name) if name == "w"
    ));

    let invalid_names = ["", &"a".repeat(64), "a\0b"];
    for name in invalid_names {
        let bytes = ModelBuilder::new()
            .tensor_at(name, &[4], 0, 0)
            .data_bytes(&[0u8; 16])
            .build();
        assert!(
            matches!(open_err(&bytes), GgufError::InvalidTensorName(_)),
            "nome inválido aceito: {name:?}"
        );
    }
}

#[test]
fn dimensoes_invalidas_ou_com_overflow() {
    let too_many = ModelBuilder::new()
        .tensor_at("t", &[1, 1, 1, 1, 1], 0, 0)
        .data_bytes(&[0u8; 16])
        .build();
    assert!(matches!(
        open_err(&too_many),
        GgufError::InvalidTensorDims { n_dims: 5, .. }
    ));

    let overflow = ModelBuilder::new()
        .tensor_at("t", &[u64::MAX, 2], 0, 0)
        .data_bytes(&[0u8; 16])
        .build();
    assert!(matches!(open_err(&overflow), GgufError::Overflow { .. }));
}

#[test]
fn tipo_de_tensor_invalido_ou_forma_incompativel() {
    for type_id in [4i32, 5, 999, -1] {
        let bytes = ModelBuilder::new()
            .tensor_at("t", &[4], type_id, 0)
            .data_bytes(&[0u8; 16])
            .build();
        assert!(matches!(
            open_err(&bytes),
            GgufError::InvalidTensorType { type_id: got, .. } if got == type_id
        ));
    }

    let bad_shape = ModelBuilder::new()
        .tensor_at("t", &[16], 8, 0)
        .data_bytes(&[0u8; 34])
        .build();
    assert!(matches!(
        open_err(&bad_shape),
        GgufError::InvalidTensorShape {
            dim0: 16,
            block_size: 32,
            ..
        }
    ));
}

#[test]
fn offset_desalinhado_ou_fora_dos_limites() {
    let misaligned = ModelBuilder::new()
        .tensor_at("t", &[4], 0, 1)
        .data_bytes(&[0u8; 32])
        .build();
    assert!(matches!(
        open_err(&misaligned),
        GgufError::MisalignedTensor {
            offset: 1,
            alignment: 32,
            ..
        }
    ));

    let out_of_bounds = ModelBuilder::new()
        .tensor_at("t", &[4], 0, 32)
        .data_bytes(&[0u8; 16])
        .build();
    assert!(matches!(
        open_err(&out_of_bounds),
        GgufError::TensorOutOfBounds {
            offset: 32,
            size: 16,
            data_len: 16,
            ..
        }
    ));

    let overflow = ModelBuilder::new()
        .tensor_at("t", &[8], 0, u64::MAX - 31)
        .data_bytes(&[])
        .build();
    assert!(matches!(open_err(&overflow), GgufError::Overflow { .. }));
}
