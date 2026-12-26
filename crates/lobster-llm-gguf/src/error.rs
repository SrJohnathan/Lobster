//! Erros de leitura e validação de arquivos GGUF.

use std::fmt;
use std::io;

/// Erros retornados pelo leitor GGUF.
///
/// Nenhuma entrada malformada deve causar panic: todas as falhas esperadas de
/// formato, limites e E/S são representadas por variantes deste enum.
#[derive(Debug)]
pub enum GgufError {
    /// Falha de E/S ao abrir ou mapear o arquivo.
    Io(io::Error),
    /// O arquivo terminou antes de completar a leitura.
    UnexpectedEof {
        /// Offset absoluto no arquivo onde a leitura começou.
        offset: u64,
        /// Quantidade de bytes necessária a partir de `offset`.
        needed: u64,
    },
    /// Os quatro primeiros bytes não são `GGUF`.
    InvalidMagic([u8; 4]),
    /// Versão GGUF não suportada (apenas 2 e 3 são aceitas).
    UnsupportedVersion(u32),
    /// Uma contagem excedeu o limite defensivo do leitor.
    LimitExceeded {
        /// Nome do campo limitado.
        what: &'static str,
        /// Valor encontrado no arquivo.
        value: u64,
        /// Limite máximo aceito.
        limit: u64,
    },
    /// Identificador de tipo de valor de metadado desconhecido.
    InvalidMetadataType(u32),
    /// Tipo de elemento de array inválido (desconhecido ou `ARRAY`).
    InvalidArrayType(u32),
    /// String de metadado ou nome de tensor não é UTF-8 válido.
    InvalidUtf8 {
        /// Offset absoluto do início dos bytes inválidos.
        offset: u64,
    },
    /// Chave de metadado inválida (vazia ou com byte NUL).
    InvalidKey(&'static str),
    /// Chave de metadado repetida.
    DuplicateKey(String),
    /// Nome de tensor inválido (vazio, longo demais ou com byte NUL).
    InvalidTensorName(&'static str),
    /// Nome de tensor repetido.
    DuplicateTensorName(String),
    /// `general.alignment` não é do tipo U32.
    InvalidAlignmentType,
    /// `general.alignment` não é uma potência de dois positiva.
    InvalidAlignment(u64),
    /// Número de dimensões do tensor fora do intervalo `0..=4`.
    InvalidTensorDims {
        /// Nome do tensor.
        name: String,
        /// Número de dimensões encontrado.
        n_dims: u32,
    },
    /// Tipo de tensor desconhecido, removido ou sem layout suportado.
    InvalidTensorType {
        /// Nome do tensor.
        name: String,
        /// Identificador recebido.
        type_id: i32,
    },
    /// A primeira dimensão não é múltipla do tamanho de bloco do tipo.
    InvalidTensorShape {
        /// Nome do tensor.
        name: String,
        /// Primeira dimensão encontrada.
        dim0: u64,
        /// Valores por bloco do tipo do tensor.
        block_size: u64,
    },
    /// Estouro aritmético ao calcular tamanhos, offsets ou elementos.
    Overflow {
        /// Operação que estourou.
        what: &'static str,
    },
    /// Falha ao reservar memória para uma estrutura derivada dos metadados.
    AllocationFailed {
        /// Estrutura que não pôde ser alocada.
        what: &'static str,
    },
    /// O offset do tensor não é múltiplo do alinhamento declarado.
    MisalignedTensor {
        /// Nome do tensor.
        name: String,
        /// Offset relativo ao início da seção de dados.
        offset: u64,
        /// Alinhamento exigido.
        alignment: u64,
    },
    /// Metadados `split.*` ausentes, inválidos ou incoerentes com o nome do arquivo.
    InvalidSplitMetadata(&'static str),
    /// Um shard esperado do conjunto dividido não foi encontrado no disco.
    SplitShardNotFound {
        /// Índice do shard ausente (a partir de zero).
        index: u64,
    },
    /// Campo de shard divergente entre os arquivos ou com o total declarado.
    SplitMismatch {
        /// Campo comparado.
        what: &'static str,
        /// Valor esperado.
        expected: u64,
        /// Valor encontrado.
        found: u64,
    },
    /// Tensor solicitado não existe no conjunto de arquivos.
    TensorNotFound(String),
    /// Os dados do tensor ultrapassam a seção de dados do arquivo.
    TensorOutOfBounds {
        /// Nome do tensor.
        name: String,
        /// Offset relativo ao início da seção de dados.
        offset: u64,
        /// Tamanho calculado em bytes.
        size: u64,
        /// Tamanho disponível da seção de dados.
        data_len: u64,
    },
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "erro de E/S: {err}"),
            Self::UnexpectedEof { offset, needed } => write!(
                f,
                "arquivo truncado: {needed} bytes necessários no offset {offset}"
            ),
            Self::InvalidMagic(magic) => write!(
                f,
                "assinatura inválida: esperado \"GGUF\", encontrado {:?}",
                String::from_utf8_lossy(magic)
            ),
            Self::UnsupportedVersion(version) => {
                write!(f, "versão GGUF não suportada: {version} (esperado 2 ou 3)")
            }
            Self::LimitExceeded { what, value, limit } => {
                write!(f, "{what} excede o limite: {value} > {limit}")
            }
            Self::InvalidMetadataType(type_id) => {
                write!(f, "tipo de metadado inválido: {type_id}")
            }
            Self::InvalidArrayType(type_id) => {
                write!(f, "tipo de elemento de array inválido: {type_id}")
            }
            Self::InvalidUtf8 { offset } => {
                write!(f, "string inválida (UTF-8) no offset {offset}")
            }
            Self::InvalidKey(reason) => write!(f, "chave de metadado inválida: {reason}"),
            Self::DuplicateKey(key) => write!(f, "chave de metadado duplicada: {key}"),
            Self::InvalidTensorName(reason) => write!(f, "nome de tensor inválido: {reason}"),
            Self::DuplicateTensorName(name) => write!(f, "nome de tensor duplicado: {name}"),
            Self::InvalidAlignmentType => {
                write!(f, "general.alignment deve ser do tipo UINT32")
            }
            Self::InvalidAlignment(value) => {
                write!(
                    f,
                    "general.alignment inválido: {value} (deve ser potência de 2)"
                )
            }
            Self::InvalidTensorDims { name, n_dims } => {
                write!(f, "tensor '{name}' tem {n_dims} dimensões (máximo 4)")
            }
            Self::InvalidTensorType { name, type_id } => {
                write!(f, "tensor '{name}' tem tipo ggml inválido: {type_id}")
            }
            Self::InvalidTensorShape {
                name,
                dim0,
                block_size,
            } => write!(
                f,
                "tensor '{name}': primeira dimensão {dim0} não é múltipla do bloco {block_size}"
            ),
            Self::Overflow { what } => write!(f, "estouro aritmético em {what}"),
            Self::AllocationFailed { what } => write!(f, "falha ao alocar {what}"),
            Self::MisalignedTensor {
                name,
                offset,
                alignment,
            } => write!(
                f,
                "tensor '{name}': offset {offset} não é múltiplo do alinhamento {alignment}"
            ),
            Self::InvalidSplitMetadata(reason) => {
                write!(f, "divisão em shards inválida: {reason}")
            }
            Self::SplitShardNotFound { index } => {
                write!(f, "shard {index} não encontrado")
            }
            Self::SplitMismatch {
                what,
                expected,
                found,
            } => write!(
                f,
                "shard divergente em {what}: esperado {expected}, encontrado {found}"
            ),
            Self::TensorNotFound(name) => write!(f, "tensor não encontrado: {name}"),
            Self::TensorOutOfBounds {
                name,
                offset,
                size,
                data_len,
            } => write!(
                f,
                "tensor '{name}' fora dos limites: offset {offset} + {size} bytes > {data_len} bytes de dados"
            ),
        }
    }
}

impl std::error::Error for GgufError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for GgufError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}
