//! Conjunto de shards GGUF: abre arquivos divididos como um único índice lógico.
//!
//! O primeiro arquivo declara `split.no`, `split.count` e `split.tensors.count`.
//! Os nomes dos demais shards são derivados do padrão
//! `prefixo-0000i-of-0000N.gguf`. Cada shard mantém seu próprio mmap; acessos a
//! tensores nunca copiam os dados.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::error::GgufError;
use crate::file::{GgufFile, SharedSource};
use crate::metadata::{Metadata, MetadataValue};
use crate::tensor::TensorInfo;

const SPLIT_NO: &str = "split.no";
const SPLIT_COUNT: &str = "split.count";
const SPLIT_TENSORS: &str = "split.tensors.count";
const SPLIT_SEPARATOR: &str = "-of-";
const GGUF_EXTENSION: &str = ".gguf";

/// Valores de `split.*` declarados no primeiro shard.
#[derive(Debug, Clone, Copy)]
struct SplitMeta {
    no: u64,
    count: u64,
    tensors: u64,
}

/// Partes do nome de um arquivo de shard (`prefixo-0000i-of-0000N.gguf`).
struct SplitName {
    prefix: String,
    index: u64,
    index_width: usize,
    count: u64,
    count_width: usize,
    suffix: String,
}

/// Conjunto de um ou mais arquivos GGUF abertos, com busca unificada de tensores.
pub struct GgufSet {
    shards: Vec<GgufFile>,
    paths: Vec<PathBuf>,
}

impl GgufSet {
    /// Abre um GGUF único ou o primeiro shard de um conjunto dividido.
    ///
    /// Quando o arquivo informado não tem metadados `split.*`, o conjunto tem
    /// um único shard. Quando tem, os demais shards são derivados do nome e
    /// validados: numeração contínua, mesma contagem de shards e de tensores
    /// declarada e nenhum nome de tensor repetido entre arquivos.
    ///
    /// # Errors
    ///
    /// Retorna [`GgufError`] para falhas de leitura, metadados `split.*`
    /// inválidos, shard ausente, contagens divergentes, tensor duplicado ou
    /// qualquer erro de validação de um shard individual.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref();
        let first = GgufFile::open(path)?;
        let Some(meta) = split_meta(first.metadata())? else {
            return Ok(Self {
                shards: vec![first],
                paths: vec![path.to_path_buf()],
            });
        };

        if meta.count == 0 {
            return Err(GgufError::InvalidSplitMetadata("split.count é zero"));
        }
        let name = parse_split_name(path).ok_or(GgufError::InvalidSplitMetadata(
            "nome do arquivo não segue o padrão -0000i-of-0000N.gguf",
        ))?;
        if name.count != meta.count {
            return Err(GgufError::InvalidSplitMetadata(
                "split.count difere do sufixo do nome do arquivo",
            ));
        }
        // O nome do arquivo é 1-based (`00001-of-0000N`), mas `split.no` é
        // 0-based; abrir qualquer shard que não seja o primeiro é rejeitado.
        if name.index != 1 {
            return Err(GgufError::InvalidSplitMetadata(
                "informe o primeiro shard (sufixo 00001)",
            ));
        }
        if meta.no != 0 {
            return Err(GgufError::SplitMismatch {
                what: SPLIT_NO,
                expected: 0,
                found: meta.no,
            });
        }
        validate_shard(&first, &meta, 0)?;

        let mut shards = Vec::with_capacity(meta.count as usize);
        shards.push(first);
        for index in 1..meta.count {
            let shard_path = sibling_path(path, &name, index + 1, meta.count);
            let shard = match GgufFile::open(&shard_path) {
                Ok(shard) => shard,
                Err(GgufError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                    return Err(GgufError::SplitShardNotFound { index });
                }
                Err(err) => return Err(err),
            };
            let shard_meta = split_meta(shard.metadata())?.ok_or(
                GgufError::InvalidSplitMetadata("shard sem metadados split.*"),
            )?;
            validate_shard(&shard, &shard_meta, index)?;
            if shard_meta.count != meta.count {
                return Err(GgufError::SplitMismatch {
                    what: SPLIT_COUNT,
                    expected: meta.count,
                    found: shard_meta.count,
                });
            }
            if shard_meta.tensors != meta.tensors {
                return Err(GgufError::SplitMismatch {
                    what: SPLIT_TENSORS,
                    expected: meta.tensors,
                    found: shard_meta.tensors,
                });
            }
            shards.push(shard);
        }
        validate_names_and_total(&shards, meta.tensors)?;

        let paths = shards
            .iter()
            .enumerate()
            .map(|(index, _)| {
                if index == 0 {
                    path.to_path_buf()
                } else {
                    sibling_path(path, &name, index as u64 + 1, meta.count)
                }
            })
            .collect();
        Ok(Self { shards, paths })
    }

    /// Indica se o conjunto tem mais de um shard.
    #[must_use]
    pub fn is_split(&self) -> bool {
        self.shards.len() > 1
    }

    /// Quantidade de arquivos abertos.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Todos os arquivos abertos, na ordem de índice.
    #[must_use]
    pub fn shards(&self) -> &[GgufFile] {
        &self.shards
    }

    /// Arquivo do shard de índice `index`, se existir.
    #[must_use]
    pub fn shard(&self, index: usize) -> Option<&GgufFile> {
        self.shards.get(index)
    }

    /// Caminho do shard de índice `index`, se existir.
    #[must_use]
    pub fn shard_path(&self, index: usize) -> Option<&Path> {
        self.paths.get(index).map(PathBuf::as_path)
    }

    /// Arquivo principal (primeiro shard), que contém os metadados do modelo.
    #[must_use]
    pub fn primary(&self) -> &GgufFile {
        &self.shards[0]
    }

    /// Versão GGUF do primeiro shard.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.primary().version()
    }

    /// Metadados do primeiro shard do conjunto.
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        self.primary().metadata()
    }

    /// Itera sobre todos os tensores do conjunto como `(shard, tensor)`.
    pub fn tensors(&self) -> impl Iterator<Item = (usize, &TensorInfo)> {
        self.shards
            .iter()
            .enumerate()
            .flat_map(|(index, shard)| shard.tensors().iter().map(move |info| (index, info)))
    }

    /// Localiza um tensor pelo nome, devolvendo o índice do shard e a informação.
    #[must_use]
    pub fn find_tensor(&self, name: &str) -> Option<(usize, &TensorInfo)> {
        self.shards
            .iter()
            .enumerate()
            .find_map(|(index, shard)| shard.tensor(name).map(|info| (index, info)))
    }

    /// Bytes de dados de um tensor pelo nome, direto do mmap do shard.
    ///
    /// # Errors
    ///
    /// Retorna [`GgufError::TensorNotFound`] se o nome não existir ou um erro
    /// de faixa se o tensor não couber na seção de dados do shard.
    pub fn tensor_data(&self, name: &str) -> Result<&[u8], GgufError> {
        let (index, info) = self
            .find_tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_owned()))?;
        self.shards[index].tensor_data(info)
    }

    /// Fonte compartilhada (mmap) e faixa absoluta dos dados de um tensor pelo nome.
    ///
    /// Mesmo contrato de [`GgufFile::tensor_shared`]: a fonte mantém o mmap
    /// vivo mesmo depois que o conjunto for descartado.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`tensor_data`](Self::tensor_data).
    pub fn tensor_shared(&self, name: &str) -> Result<(SharedSource, usize, usize), GgufError> {
        let (index, info) = self
            .find_tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_owned()))?;
        self.shards[index].tensor_shared(info)
    }
}

/// Lê os três metadados `split.*`; retorna `None` se nenhum estiver presente.
fn split_meta(metadata: &Metadata) -> Result<Option<SplitMeta>, GgufError> {
    let no = metadata.get(SPLIT_NO);
    let count = metadata.get(SPLIT_COUNT);
    let tensors = metadata.get(SPLIT_TENSORS);
    if no.is_none() && count.is_none() && tensors.is_none() {
        return Ok(None);
    }
    let no = split_int(no)?;
    let count = split_int(count)?;
    let tensors = split_int(tensors)?;
    Ok(Some(SplitMeta { no, count, tensors }))
}

/// Converte um valor inteiro de split para `u64`, rejeitando ausência, tipo
/// errado e valores negativos.
fn split_int(value: Option<&MetadataValue>) -> Result<u64, GgufError> {
    let value = value.ok_or(GgufError::InvalidSplitMetadata("metadado split ausente"))?;
    let signed = match value {
        MetadataValue::U8(v) => i64::from(*v),
        MetadataValue::U16(v) => i64::from(*v),
        MetadataValue::U32(v) => i64::from(*v),
        MetadataValue::U64(v) => i64::try_from(*v)
            .map_err(|_| GgufError::InvalidSplitMetadata("valor de split fora do intervalo"))?,
        MetadataValue::I8(v) => i64::from(*v),
        MetadataValue::I16(v) => i64::from(*v),
        MetadataValue::I32(v) => i64::from(*v),
        MetadataValue::I64(v) => *v,
        _ => {
            return Err(GgufError::InvalidSplitMetadata(
                "metadado split não é inteiro",
            ));
        }
    };
    if signed < 0 {
        return Err(GgufError::InvalidSplitMetadata("valor de split negativo"));
    }
    Ok(signed as u64)
}

/// Confere `split.no` do shard contra a posição esperada.
fn validate_shard(
    shard: &GgufFile,
    meta: &SplitMeta,
    expected_index: u64,
) -> Result<(), GgufError> {
    if meta.no != expected_index {
        return Err(GgufError::SplitMismatch {
            what: SPLIT_NO,
            expected: expected_index,
            found: meta.no,
        });
    }
    if shard.tensors().len() as u64 > meta.tensors {
        return Err(GgufError::SplitMismatch {
            what: SPLIT_TENSORS,
            expected: meta.tensors,
            found: shard.tensors().len() as u64,
        });
    }
    Ok(())
}

/// Garante nomes de tensor únicos entre shards e total igual a `expected`.
fn validate_names_and_total(shards: &[GgufFile], expected: u64) -> Result<(), GgufError> {
    let mut seen = HashSet::new();
    let mut total = 0u64;
    for shard in shards {
        for info in shard.tensors() {
            if !seen.insert(info.name()) {
                return Err(GgufError::DuplicateTensorName(info.name().to_owned()));
            }
            total += 1;
        }
    }
    if total != expected {
        return Err(GgufError::SplitMismatch {
            what: SPLIT_TENSORS,
            expected,
            found: total,
        });
    }
    Ok(())
}

/// Extrai prefixo, índice, larguras e sufixo do nome de um shard.
fn parse_split_name(path: &Path) -> Option<SplitName> {
    let file_name = path.file_name()?.to_str()?;
    let stem = file_name.strip_suffix(GGUF_EXTENSION)?;
    let marker = stem.rfind(SPLIT_SEPARATOR)?;
    let head = &stem[..marker];
    let count_part = &stem[marker + SPLIT_SEPARATOR.len()..];
    let dash = head.rfind('-')?;
    let prefix = &head[..dash];
    let index_part = &head[dash + 1..];
    let all_digits = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    if !all_digits(index_part) || !all_digits(count_part) {
        return None;
    }
    Some(SplitName {
        prefix: prefix.to_owned(),
        index: index_part.parse().ok()?,
        index_width: index_part.len(),
        count: count_part.parse().ok()?,
        count_width: count_part.len(),
        suffix: GGUF_EXTENSION.to_owned(),
    })
}

/// Monta o caminho do shard `file_number` (1-based) no mesmo diretório.
fn sibling_path(first: &Path, name: &SplitName, file_number: u64, count: u64) -> PathBuf {
    let file_name = format!(
        "{}-{:0width$}-of-{:0count_width$}{}",
        name.prefix,
        file_number,
        count,
        name.suffix,
        width = name.index_width,
        count_width = name.count_width
    );
    let parent = first.parent().unwrap_or_else(|| Path::new(""));
    parent.join(file_name)
}
