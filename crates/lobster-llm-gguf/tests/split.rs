//! Testes de abertura de arquivos GGUF divididos em shards.

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{ModelBuilder, write_temp};
use lobster_llm_gguf::{GgmlType, GgufError, GgufSet};
use tempfile::TempDir;

/// Monta um shard com os metadados `split.*` informados e os tensores dados.
fn shard(no: i32, count: u16, total: i32, tensors: &[(&str, &[u8])]) -> Vec<u8> {
    let mut builder = ModelBuilder::new()
        .meta_str("general.architecture", "llama")
        .meta_i32("split.no", no)
        .meta_u16("split.count", count)
        .meta_i32("split.tensors.count", total);
    for (name, payload) in tensors {
        // 8 elementos F32 = 32 bytes: um bloco de 32 bytes por tensor.
        builder = builder.tensor(name, &[8], 0, payload);
    }
    builder.build()
}

/// Cria um diretório temporário com os shards nomeados no padrão do GGUF.
fn split_dir(shards: &[(usize, Vec<u8>)], count: usize) -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("diretório temporário");
    for (index, bytes) in shards {
        let name = format!("modelo-{:05}-of-{:05}.gguf", index + 1, count);
        fs::write(dir.path().join(name), bytes).expect("gravar shard");
    }
    let first = dir
        .path()
        .join(format!("modelo-{:05}-of-{:05}.gguf", 1, count));
    (dir, first)
}

fn payload(seed: u8) -> Vec<u8> {
    vec![seed; 32]
}

#[test]
fn gguf_unico_continua_funcionando() {
    let bytes = ModelBuilder::new()
        .tensor("a", &[8], 0, &payload(1))
        .build();
    let file = write_temp(&bytes);
    let set = GgufSet::open(file.path()).expect("abrir único");
    assert_eq!(set.shard_count(), 1);
    assert!(!set.is_split());
    let (index, info) = set.find_tensor("a").expect("tensor a");
    assert_eq!(index, 0);
    assert_eq!(info.ggml_type(), GgmlType::F32);
    assert_eq!(set.tensors().count(), 1);
    assert_eq!(set.tensor_data("a").expect("dados"), payload(1).as_slice());
    assert!(matches!(
        set.tensor_data("ausente"),
        Err(GgufError::TensorNotFound(_))
    ));
}

#[test]
fn abre_dois_shards_e_localiza_tensores() {
    let first = shard(0, 2, 3, &[("a", &payload(1)), ("b", &payload(2))]);
    let second = shard(1, 2, 3, &[("c", &payload(3))]);
    let (_dir, path) = split_dir(&[(0, first), (1, second)], 2);

    let set = GgufSet::open(&path).expect("abrir conjunto");
    assert!(set.is_split());
    assert_eq!(set.shard_count(), 2);
    assert_eq!(set.tensors().count(), 3);
    assert_eq!(set.find_tensor("a").expect("a").0, 0);
    let (index, info_c) = set.find_tensor("c").expect("c");
    assert_eq!(index, 1);
    assert_eq!(info_c.name(), "c");
    assert_eq!(
        set.tensor_data("c").expect("dados c"),
        payload(3).as_slice()
    );
    let (source, offset, len) = set.tensor_shared("c").expect("mmap c");
    assert_eq!(len, 32);
    assert_eq!(
        source.as_ref().as_ref()[offset..offset + len],
        payload(3)[..]
    );
    assert!(set.shard_path(1).is_some_and(|p| p.exists()));
}

#[test]
fn erro_quando_shard_ausente() {
    let first = shard(0, 2, 2, &[("a", &payload(1))]);
    let (_dir, path) = split_dir(&[(0, first)], 2);
    let err = GgufSet::open(&path).err().expect("deve falhar");
    assert!(matches!(err, GgufError::SplitShardNotFound { index: 1 }));
}

#[test]
fn erro_em_contagem_de_shards_divergente() {
    let first = shard(0, 2, 2, &[("a", &payload(1))]);
    let second = shard(1, 3, 2, &[("b", &payload(2))]);
    let (_dir, path) = split_dir(&[(0, first), (1, second)], 2);
    let err = GgufSet::open(&path).err().expect("deve falhar");
    assert!(matches!(
        err,
        GgufError::SplitMismatch {
            what: "split.count",
            ..
        }
    ));
}

#[test]
fn erro_em_total_de_tensores_divergente() {
    let first = shard(0, 2, 2, &[("a", &payload(1))]);
    let second = shard(1, 2, 2, &[("b", &payload(2)), ("c", &payload(3))]);
    let (_dir, path) = split_dir(&[(0, first), (1, second)], 2);
    let err = GgufSet::open(&path).err().expect("deve falhar");
    assert!(matches!(
        err,
        GgufError::SplitMismatch {
            what: "split.tensors.count",
            expected: 2,
            found: 3
        }
    ));
}

#[test]
fn erro_em_nome_de_tensor_duplicado_entre_shards() {
    let first = shard(0, 2, 2, &[("a", &payload(1))]);
    let second = shard(1, 2, 2, &[("a", &payload(2))]);
    let (_dir, path) = split_dir(&[(0, first), (1, second)], 2);
    let err = GgufSet::open(&path).err().expect("deve falhar");
    assert!(matches!(err, GgufError::DuplicateTensorName(name) if name == "a"));
}

#[test]
fn erro_ao_abrir_shard_fora_do_primeiro() {
    let first = shard(0, 2, 2, &[("a", &payload(1))]);
    let second = shard(1, 2, 2, &[("b", &payload(2))]);
    let (_dir, first_path) = split_dir(&[(0, first), (1, second)], 2);
    let second_path = first_path.with_file_name("modelo-00002-of-00002.gguf");
    let err = GgufSet::open(&second_path).err().expect("deve falhar");
    assert!(matches!(err, GgufError::InvalidSplitMetadata(_)));
}

#[test]
fn erro_com_split_incompleto() {
    // Só `split.no`, sem `split.count`/`split.tensors.count`.
    let bytes = ModelBuilder::new()
        .meta_i32("split.no", 0)
        .tensor("a", &[8], 0, &payload(1))
        .build();
    let file = write_temp(&bytes);
    let err = GgufSet::open(file.path()).err().expect("deve falhar");
    assert!(matches!(err, GgufError::InvalidSplitMetadata(_)));
}

#[test]
fn erro_quando_nome_nao_segue_o_padrao() {
    let bytes = shard(0, 2, 1, &[("a", &payload(1))]);
    let file = write_temp(&bytes);
    let err = GgufSet::open(file.path()).err().expect("deve falhar");
    assert!(matches!(err, GgufError::InvalidSplitMetadata(_)));
}

#[test]
fn erro_quando_no_do_shard_nao_bate_com_a_posicao() {
    let first = shard(0, 2, 2, &[("a", &payload(1))]);
    let second = shard(0, 2, 2, &[("b", &payload(2))]);
    let (_dir, path) = split_dir(&[(0, first), (1, second)], 2);
    let err = GgufSet::open(&path).err().expect("deve falhar");
    assert!(matches!(
        err,
        GgufError::SplitMismatch {
            what: "split.no",
            expected: 1,
            found: 0
        }
    ));
}

#[test]
fn nome_de_shard_com_mais_digitos_e_aceito() {
    let first = shard(0, 2, 2, &[("a", &payload(1))]);
    let second = shard(1, 2, 2, &[("b", &payload(2))]);
    let dir = tempfile::tempdir().expect("diretório temporário");
    fs::write(dir.path().join("m-000001-of-000002.gguf"), first).expect("gravar");
    fs::write(dir.path().join("m-000002-of-000002.gguf"), second).expect("gravar");
    let path = dir.path().join("m-000001-of-000002.gguf");
    let set = GgufSet::open(Path::new(&path)).expect("abrir");
    assert_eq!(set.shard_count(), 2);
    assert_eq!(set.tensors().count(), 2);
}
