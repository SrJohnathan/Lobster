//! Valores e coleção de metadados GGUF.

use std::fmt;

use crate::types::GgufType;

/// Valor de um metadado GGUF, já decodificado.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    /// Inteiro sem sinal de 8 bits.
    U8(u8),
    /// Inteiro com sinal de 8 bits.
    I8(i8),
    /// Inteiro sem sinal de 16 bits.
    U16(u16),
    /// Inteiro com sinal de 16 bits.
    I16(i16),
    /// Inteiro sem sinal de 32 bits.
    U32(u32),
    /// Inteiro com sinal de 32 bits.
    I32(i32),
    /// Ponto flutuante de 32 bits.
    F32(f32),
    /// Booleano.
    Bool(bool),
    /// String UTF-8.
    String(String),
    /// Array homogêneo de valores escalares.
    Array(ArrayValue),
    /// Inteiro sem sinal de 64 bits.
    U64(u64),
    /// Inteiro com sinal de 64 bits.
    I64(i64),
    /// Ponto flutuante de 64 bits.
    F64(f64),
}

impl MetadataValue {
    /// Nome do tipo do valor, conforme o formato GGUF.
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::U8(_) => "uint8",
            Self::I8(_) => "int8",
            Self::U16(_) => "uint16",
            Self::I16(_) => "int16",
            Self::U32(_) => "uint32",
            Self::I32(_) => "int32",
            Self::F32(_) => "float32",
            Self::Bool(_) => "bool",
            Self::String(_) => "string",
            Self::Array(_) => "array",
            Self::U64(_) => "uint64",
            Self::I64(_) => "int64",
            Self::F64(_) => "float64",
        }
    }

    /// Retorna o texto interno quando o valor é uma string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Retorna o inteiro sem sinal de 32 bits quando o valor é `U32`.
    #[must_use]
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(value) => Some(*value),
            _ => None,
        }
    }

    /// Retorna o inteiro sem sinal de 64 bits quando o valor é `U64`.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(value) => Some(*value),
            _ => None,
        }
    }

    /// Retorna o booleano quando o valor é `Bool`.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// Retorna o array quando o valor é `Array`.
    #[must_use]
    pub fn as_array(&self) -> Option<&ArrayValue> {
        match self {
            Self::Array(array) => Some(array),
            _ => None,
        }
    }
}

impl fmt::Display for MetadataValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::U8(v) => write!(f, "{v}"),
            Self::I8(v) => write!(f, "{v}"),
            Self::U16(v) => write!(f, "{v}"),
            Self::I16(v) => write!(f, "{v}"),
            Self::U32(v) => write!(f, "{v}"),
            Self::I32(v) => write!(f, "{v}"),
            Self::F32(v) => write!(f, "{v}"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::String(v) => write!(f, "{v:?}"),
            Self::Array(array) => write!(f, "{array}"),
            Self::U64(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::F64(v) => write!(f, "{v}"),
        }
    }
}

/// Array homogêneo de valores escalares de um metadado GGUF.
#[derive(Debug, Clone, PartialEq)]
pub enum ArrayValue {
    /// Array de `uint8`.
    U8(Vec<u8>),
    /// Array de `int8`.
    I8(Vec<i8>),
    /// Array de `uint16`.
    U16(Vec<u16>),
    /// Array de `int16`.
    I16(Vec<i16>),
    /// Array de `uint32`.
    U32(Vec<u32>),
    /// Array de `int32`.
    I32(Vec<i32>),
    /// Array de `float32`.
    F32(Vec<f32>),
    /// Array de `bool`.
    Bool(Vec<bool>),
    /// Array de `string`.
    String(Vec<String>),
    /// Array de `uint64`.
    U64(Vec<u64>),
    /// Array de `int64`.
    I64(Vec<i64>),
    /// Array de `float64`.
    F64(Vec<f64>),
}

impl ArrayValue {
    /// Tipo dos elementos do array.
    #[must_use]
    pub fn element_type(&self) -> GgufType {
        match self {
            Self::U8(_) => GgufType::U8,
            Self::I8(_) => GgufType::I8,
            Self::U16(_) => GgufType::U16,
            Self::I16(_) => GgufType::I16,
            Self::U32(_) => GgufType::U32,
            Self::I32(_) => GgufType::I32,
            Self::F32(_) => GgufType::F32,
            Self::Bool(_) => GgufType::Bool,
            Self::String(_) => GgufType::String,
            Self::U64(_) => GgufType::U64,
            Self::I64(_) => GgufType::I64,
            Self::F64(_) => GgufType::F64,
        }
    }

    /// Quantidade de elementos do array.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::String(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    /// Informa se o array não tem elementos.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retorna os elementos quando o array é de strings.
    #[must_use]
    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            Self::String(values) => Some(values),
            _ => None,
        }
    }

    /// Retorna os elementos quando o array é de `int32`.
    #[must_use]
    pub fn as_i32s(&self) -> Option<&[i32]> {
        match self {
            Self::I32(values) => Some(values),
            _ => None,
        }
    }

    /// Retorna os elementos quando o array é de `float32`.
    #[must_use]
    pub fn as_f32s(&self) -> Option<&[f32]> {
        match self {
            Self::F32(values) => Some(values),
            _ => None,
        }
    }

    /// Retorna os elementos quando o array é de `uint32`.
    #[must_use]
    pub fn as_u32s(&self) -> Option<&[u32]> {
        match self {
            Self::U32(values) => Some(values),
            _ => None,
        }
    }
}

impl fmt::Display for ArrayValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "array<{}>[{}]", self.element_type().as_str(), self.len())
    }
}

/// Metadados de um arquivo GGUF, preservando a ordem original das chaves.
#[derive(Debug, Default, Clone)]
pub struct Metadata {
    entries: Vec<(String, MetadataValue)>,
}

impl Metadata {
    /// Cria a coleção a partir de entradas já validadas pelo parser.
    pub(crate) fn from_entries(entries: Vec<(String, MetadataValue)>) -> Self {
        Self { entries }
    }

    /// Quantidade de pares chave-valor.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Informa se não há metadados.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Itera sobre os pares chave-valor na ordem do arquivo.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &MetadataValue)> {
        self.entries
            .iter()
            .map(|(key, value)| (key.as_str(), value))
    }

    /// Busca o valor associado a uma chave.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.entries
            .iter()
            .find(|(candidate, _)| candidate == key)
            .map(|(_, value)| value)
    }

    /// Atalho para obter uma string de metadado.
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(MetadataValue::as_str)
    }

    /// Atalho para obter um `uint32` de metadado.
    #[must_use]
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.get(key).and_then(MetadataValue::as_u32)
    }

    /// Atalho para obter um booleano de metadado.
    #[must_use]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(MetadataValue::as_bool)
    }
}
