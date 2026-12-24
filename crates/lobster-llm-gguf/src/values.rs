//! Decodificação de valores de metadados GGUF (escalares e arrays).

use crate::error::GgufError;
use crate::metadata::{ArrayValue, MetadataValue};
use crate::reader::Cursor;
use crate::types::GgufType;

/// Limite defensivo para a quantidade de elementos de um array de metadados.
const MAX_ARRAY_ELEMENTS: u64 = 1_000_000_000;

/// Lê um valor de metadado a partir do identificador de tipo GGUF.
pub(crate) fn parse_value(
    cursor: &mut Cursor<'_>,
    type_id: u32,
) -> Result<MetadataValue, GgufError> {
    let ty = GgufType::from_u32(type_id).ok_or(GgufError::InvalidMetadataType(type_id))?;
    let value = match ty {
        GgufType::U8 => MetadataValue::U8(cursor.read_u8()?),
        GgufType::I8 => MetadataValue::I8(cursor.read_i8()?),
        GgufType::U16 => MetadataValue::U16(cursor.read_u16()?),
        GgufType::I16 => MetadataValue::I16(cursor.read_i16()?),
        GgufType::U32 => MetadataValue::U32(cursor.read_u32()?),
        GgufType::I32 => MetadataValue::I32(cursor.read_i32()?),
        GgufType::F32 => MetadataValue::F32(cursor.read_f32()?),
        GgufType::Bool => MetadataValue::Bool(cursor.read_bool()?),
        GgufType::String => MetadataValue::String(cursor.read_string()?),
        GgufType::Array => MetadataValue::Array(parse_array(cursor)?),
        GgufType::U64 => MetadataValue::U64(cursor.read_u64()?),
        GgufType::I64 => MetadataValue::I64(cursor.read_i64()?),
        GgufType::F64 => MetadataValue::F64(cursor.read_f64()?),
    };
    Ok(value)
}

/// Lê um array homogêneo de escalares.
///
/// Arrays aninhados não são permitidos pelo GGUF e são rejeitados. A contagem é
/// limitada pelo espaço restante no arquivo antes de reservar memória.
fn parse_array(cursor: &mut Cursor<'_>) -> Result<ArrayValue, GgufError> {
    let element_type_id = cursor.read_u32()?;
    let element_type =
        GgufType::from_u32(element_type_id).ok_or(GgufError::InvalidArrayType(element_type_id))?;
    if element_type == GgufType::Array {
        return Err(GgufError::InvalidArrayType(element_type_id));
    }

    let count = cursor.read_u64()?;
    if count > MAX_ARRAY_ELEMENTS {
        return Err(GgufError::LimitExceeded {
            what: "elementos do array",
            value: count,
            limit: MAX_ARRAY_ELEMENTS,
        });
    }

    // Cada elemento ocupa pelo menos o tamanho do prefixo (string) ou do escalar.
    let min_size = match element_type {
        GgufType::String => 8u64,
        other => other.fixed_size().map_or(0, |size| size as u64),
    };
    let needed = count.checked_mul(min_size).ok_or(GgufError::Overflow {
        what: "tamanho do array",
    })?;
    if needed > cursor.remaining() as u64 {
        return Err(GgufError::UnexpectedEof {
            offset: cursor.position() as u64,
            needed,
        });
    }

    let count = usize::try_from(count).map_err(|_| GgufError::Overflow {
        what: "elementos do array",
    })?;

    let array = match element_type {
        GgufType::U8 => {
            let mut values = allocate::<u8>(count, "array de uint8")?;
            for _ in 0..count {
                values.push(cursor.read_u8()?);
            }
            ArrayValue::U8(values)
        }
        GgufType::I8 => {
            let mut values = allocate::<i8>(count, "array de int8")?;
            for _ in 0..count {
                values.push(cursor.read_i8()?);
            }
            ArrayValue::I8(values)
        }
        GgufType::U16 => {
            let mut values = allocate::<u16>(count, "array de uint16")?;
            for _ in 0..count {
                values.push(cursor.read_u16()?);
            }
            ArrayValue::U16(values)
        }
        GgufType::I16 => {
            let mut values = allocate::<i16>(count, "array de int16")?;
            for _ in 0..count {
                values.push(cursor.read_i16()?);
            }
            ArrayValue::I16(values)
        }
        GgufType::U32 => {
            let mut values = allocate::<u32>(count, "array de uint32")?;
            for _ in 0..count {
                values.push(cursor.read_u32()?);
            }
            ArrayValue::U32(values)
        }
        GgufType::I32 => {
            let mut values = allocate::<i32>(count, "array de int32")?;
            for _ in 0..count {
                values.push(cursor.read_i32()?);
            }
            ArrayValue::I32(values)
        }
        GgufType::F32 => {
            let mut values = allocate::<f32>(count, "array de float32")?;
            for _ in 0..count {
                values.push(cursor.read_f32()?);
            }
            ArrayValue::F32(values)
        }
        GgufType::Bool => {
            let mut values = allocate::<bool>(count, "array de bool")?;
            for _ in 0..count {
                values.push(cursor.read_bool()?);
            }
            ArrayValue::Bool(values)
        }
        GgufType::String => {
            let mut values = allocate::<String>(count, "array de strings")?;
            for _ in 0..count {
                values.push(cursor.read_string()?);
            }
            ArrayValue::String(values)
        }
        GgufType::U64 => {
            let mut values = allocate::<u64>(count, "array de uint64")?;
            for _ in 0..count {
                values.push(cursor.read_u64()?);
            }
            ArrayValue::U64(values)
        }
        GgufType::I64 => {
            let mut values = allocate::<i64>(count, "array de int64")?;
            for _ in 0..count {
                values.push(cursor.read_i64()?);
            }
            ArrayValue::I64(values)
        }
        GgufType::F64 => {
            let mut values = allocate::<f64>(count, "array de float64")?;
            for _ in 0..count {
                values.push(cursor.read_f64()?);
            }
            ArrayValue::F64(values)
        }
        // Rejeitado no início de parse_array.
        GgufType::Array => return Err(GgufError::InvalidArrayType(element_type_id)),
    };

    Ok(array)
}

/// Reserva capacidade exata sem abortar em caso de falha de alocação.
fn allocate<T>(count: usize, what: &'static str) -> Result<Vec<T>, GgufError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| GgufError::AllocationFailed { what })?;
    Ok(values)
}
