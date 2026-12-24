//! Parser do cabeçalho, metadados, índice de tensores e seção de dados GGUF.

use std::collections::HashSet;

use crate::error::GgufError;
use crate::ggml_type::GgmlType;
use crate::metadata::Metadata;
use crate::reader::Cursor;
use crate::tensor::TensorInfo;
use crate::values;

/// Limite defensivo para contagens de metadados e tensores.
const MAX_COLLECTION_ENTRIES: u64 = 1_000_000;
/// Tamanho máximo do nome de um tensor, equivalente a `GGML_MAX_NAME`.
const MAX_TENSOR_NAME_LEN: usize = 64;
/// Número máximo de dimensões suportado pelo ggml.
const MAX_DIMS: u32 = 4;
/// Alinhamento padrão da seção de dados quando `general.alignment` está ausente.
const DEFAULT_ALIGNMENT: u64 = 32;
/// Chave de metadado que define o alinhamento da seção de dados.
const ALIGNMENT_KEY: &str = "general.alignment";

/// Resultado do parsing de um arquivo GGUF validado.
pub(crate) struct ParsedGguf {
    pub(crate) version: u32,
    pub(crate) metadata: Metadata,
    pub(crate) tensors: Vec<TensorInfo>,
    pub(crate) data_offset: usize,
    pub(crate) alignment: u64,
}

/// Valida e decodifica um arquivo GGUF a partir dos bytes completos.
///
/// A validação cobre assinatura, versão, contagens, strings, tipos, dimensões,
/// alinhamento e limites da seção de dados. Qualquer inconsistência retorna um
/// [`GgufError`] sem panic.
pub(crate) fn parse(bytes: &[u8]) -> Result<ParsedGguf, GgufError> {
    let mut cursor = Cursor::new(bytes);

    let magic = cursor.read_array::<4>()?;
    if &magic != b"GGUF" {
        return Err(GgufError::InvalidMagic(magic));
    }

    let version = cursor.read_u32()?;
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let n_tensors = cursor.read_u64()?;
    check_limit("número de tensores", n_tensors, MAX_COLLECTION_ENTRIES)?;
    let n_kv = cursor.read_u64()?;
    check_limit("número de metadados", n_kv, MAX_COLLECTION_ENTRIES)?;

    let metadata = parse_metadata(&mut cursor, n_kv)?;
    let alignment = parse_alignment(&metadata)?;
    let tensors = parse_tensors(&mut cursor, n_tensors)?;

    // A seção de dados começa alinhada quando há ao menos um tensor.
    let data_offset = if tensors.is_empty() {
        cursor.position()
    } else {
        let aligned = align_up(cursor.position() as u64, alignment)?;
        usize::try_from(aligned).map_err(|_| GgufError::Overflow {
            what: "offset da seção de dados",
        })?
    };
    if data_offset > bytes.len() {
        return Err(GgufError::UnexpectedEof {
            offset: bytes.len() as u64,
            needed: (data_offset - bytes.len()) as u64,
        });
    }

    let data_len = (bytes.len() - data_offset) as u64;
    validate_tensors(&tensors, data_len, alignment)?;

    Ok(ParsedGguf {
        version,
        metadata,
        tensors,
        data_offset,
        alignment,
    })
}

/// Lê todos os pares chave-valor, rejeitando chaves vazias, com NUL ou duplicadas.
fn parse_metadata(cursor: &mut Cursor<'_>, n_kv: u64) -> Result<Metadata, GgufError> {
    let mut entries = Vec::with_capacity(n_kv.min(64) as usize);
    let mut seen = HashSet::new();

    for _ in 0..n_kv {
        let key = cursor.read_string()?;
        if key.is_empty() {
            return Err(GgufError::InvalidKey("chave vazia"));
        }
        if key.contains('\0') {
            return Err(GgufError::InvalidKey("chave contém byte NUL"));
        }
        if !seen.insert(key.clone()) {
            return Err(GgufError::DuplicateKey(key));
        }

        let type_id = cursor.read_u32()?;
        let value = values::parse_value(cursor, type_id)?;
        entries.push((key, value));
    }

    Ok(Metadata::from_entries(entries))
}

/// Lê o alinhamento declarado em `general.alignment`, ou usa o padrão 32.
fn parse_alignment(metadata: &Metadata) -> Result<u64, GgufError> {
    let Some(value) = metadata.get(ALIGNMENT_KEY) else {
        return Ok(DEFAULT_ALIGNMENT);
    };
    let Some(alignment) = value.as_u32() else {
        return Err(GgufError::InvalidAlignmentType);
    };
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgufError::InvalidAlignment(u64::from(alignment)));
    }
    Ok(u64::from(alignment))
}

/// Lê as informações de todos os tensores, validando nomes, formas e tipos.
fn parse_tensors(cursor: &mut Cursor<'_>, n_tensors: u64) -> Result<Vec<TensorInfo>, GgufError> {
    let mut tensors = Vec::with_capacity(n_tensors.min(64) as usize);
    let mut seen_names = HashSet::new();

    for _ in 0..n_tensors {
        let name = cursor.read_string()?;
        validate_tensor_name(&name)?;
        if !seen_names.insert(name.clone()) {
            return Err(GgufError::DuplicateTensorName(name));
        }

        let n_dims = cursor.read_u32()?;
        if n_dims > MAX_DIMS {
            return Err(GgufError::InvalidTensorDims { name, n_dims });
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(cursor.read_u64()?);
        }

        let element_count = element_count(&dims)?;

        let type_id = cursor.read_i32()?;
        let ggml_type =
            GgmlType::from_i32(type_id).ok_or_else(|| GgufError::InvalidTensorType {
                name: name.clone(),
                type_id,
            })?;
        let block_size = ggml_type.block_size();
        let dim0 = dims.first().copied().unwrap_or(1);
        if dim0 % block_size != 0 {
            return Err(GgufError::InvalidTensorShape {
                name,
                dim0,
                block_size,
            });
        }
        let byte_size = (element_count / block_size)
            .checked_mul(ggml_type.type_size())
            .ok_or(GgufError::Overflow {
                what: "tamanho do tensor",
            })?;

        let offset = cursor.read_u64()?;
        tensors.push(TensorInfo::new(
            name,
            dims,
            ggml_type,
            offset,
            element_count,
            byte_size,
        ));
    }

    Ok(tensors)
}

/// Valida o nome de um tensor antes de usá-lo em mensagens e índices.
fn validate_tensor_name(name: &str) -> Result<(), GgufError> {
    if name.is_empty() {
        return Err(GgufError::InvalidTensorName("nome vazio"));
    }
    if name.len() >= MAX_TENSOR_NAME_LEN {
        return Err(GgufError::InvalidTensorName("nome longo demais"));
    }
    if name.contains('\0') {
        return Err(GgufError::InvalidTensorName("nome contém byte NUL"));
    }
    Ok(())
}

/// Calcula o total de elementos do tensor com multiplicação verificada.
///
/// Um tensor sem dimensões explícitas equivale a um escalar (produto vazio = 1),
/// mesma convenção adotada pelo ggml.
fn element_count(dims: &[u64]) -> Result<u64, GgufError> {
    let mut count = 1u64;
    for &dim in dims {
        count = count.checked_mul(dim).ok_or(GgufError::Overflow {
            what: "número de elementos do tensor",
        })?;
    }
    Ok(count)
}

/// Garante que cada tensor está alinhado e cabe na seção de dados.
fn validate_tensors(
    tensors: &[TensorInfo],
    data_len: u64,
    alignment: u64,
) -> Result<(), GgufError> {
    for tensor in tensors {
        if tensor.offset() % alignment != 0 {
            return Err(GgufError::MisalignedTensor {
                name: tensor.name().to_owned(),
                offset: tensor.offset(),
                alignment,
            });
        }
        let end = tensor
            .offset()
            .checked_add(tensor.byte_size())
            .ok_or(GgufError::Overflow {
                what: "fim dos dados do tensor",
            })?;
        if end > data_len {
            return Err(GgufError::TensorOutOfBounds {
                name: tensor.name().to_owned(),
                offset: tensor.offset(),
                size: tensor.byte_size(),
                data_len,
            });
        }
    }
    Ok(())
}

/// Arredonda `value` para o próximo múltiplo de `alignment` (potência de dois).
fn align_up(value: u64, alignment: u64) -> Result<u64, GgufError> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .ok_or(GgufError::Overflow {
                what: "alinhamento da seção de dados",
            })
    }
}

/// Rejeita contagens acima do limite defensivo.
fn check_limit(what: &'static str, value: u64, limit: u64) -> Result<(), GgufError> {
    if value > limit {
        return Err(GgufError::LimitExceeded { what, value, limit });
    }
    Ok(())
}
