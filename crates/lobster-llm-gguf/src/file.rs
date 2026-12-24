//! Arquivo GGUF aberto com os dados mapeados em memória.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};

use crate::error::GgufError;
use crate::metadata::Metadata;
use crate::parser;
use crate::tensor::TensorInfo;

/// Fonte compartilhada de bytes (mmap) para tensores sem cópia.
pub type SharedSource = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// Arquivo GGUF aberto e validado, com a seção de dados acessível por mmap.
///
/// O arquivo mapeado não deve ser modificado por outro processo enquanto esta
/// estrutura existir; alterações concorrentes de tamanho podem invalidar o
/// mapeamento no nível do sistema operacional.
pub struct GgufFile {
    mmap: Arc<Mmap>,
    version: u32,
    metadata: Metadata,
    tensors: Vec<TensorInfo>,
    data_offset: usize,
    alignment: u64,
}

impl GgufFile {
    /// Abre, mapeia e valida um arquivo GGUF no caminho informado.
    ///
    /// Retorna [`GgufError`] para falhas de E/S, arquivo vazio, assinatura ou
    /// versão inválidas, metadados malformados, tensores fora dos limites ou
    /// qualquer outra inconsistência detectada pelo parser.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        if file.metadata()?.len() == 0 {
            return Err(GgufError::UnexpectedEof {
                offset: 0,
                needed: 4,
            });
        }

        // SAFETY: o mapeamento somente-leitura cobre o arquivo aberto e o
        // `Mmap` resultante permanece vivo enquanto `GgufFile` existir. O
        // chamador deve garantir que o arquivo não seja truncado por outro
        // processo durante o uso (documentado em `GgufFile`).
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        Self::from_mmap(mmap)
    }

    /// Valida o conteúdo mapeado e monta a estrutura final.
    fn from_mmap(mmap: Mmap) -> Result<Self, GgufError> {
        let parsed = parser::parse(&mmap)?;
        Ok(Self {
            mmap: Arc::new(mmap),
            version: parsed.version,
            metadata: parsed.metadata,
            tensors: parsed.tensors,
            data_offset: parsed.data_offset,
            alignment: parsed.alignment,
        })
    }

    /// Versão do formato GGUF (2 ou 3).
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Metadados do arquivo, na ordem original.
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Informações de todos os tensores, na ordem do arquivo.
    #[must_use]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Busca a informação de um tensor pelo nome.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name() == name)
    }

    /// Alinhamento da seção de dados em bytes.
    #[must_use]
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Offset absoluto no arquivo onde começa a seção de dados.
    #[must_use]
    pub fn data_offset(&self) -> u64 {
        self.data_offset as u64
    }

    /// Fatia com toda a seção de dados do arquivo.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.mmap[self.data_offset..]
    }

    /// Fonte compartilhada (mmap) e faixa absoluta dos bytes de um tensor.
    ///
    /// Retorna `(fonte, offset, tamanho)`: `offset` é absoluto no arquivo
    /// mapeado e `tamanho` são os bytes do tensor. A fonte mantém o mmap vivo
    /// mesmo depois que o `GgufFile` for descartado.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`tensor_data`](Self::tensor_data).
    pub fn tensor_shared(
        &self,
        tensor: &TensorInfo,
    ) -> Result<(SharedSource, usize, usize), GgufError> {
        let data = self.tensor_data(tensor)?;
        let start = usize::try_from(tensor.offset()).map_err(|_| GgufError::Overflow {
            what: "offset do tensor",
        })?;
        let absolute = self
            .data_offset
            .checked_add(start)
            .ok_or(GgufError::Overflow {
                what: "offset absoluto do tensor",
            })?;
        let mmap: Arc<Mmap> = Arc::clone(&self.mmap);
        let source: SharedSource = mmap;
        Ok((source, absolute, data.len()))
    }

    /// Retorna os bytes dos dados de um tensor.
    ///
    /// Os limites já foram validados no parsing, mas a fatia é conferida
    /// novamente para que tensores construídos por outros meios não causem panic.
    pub fn tensor_data(&self, tensor: &TensorInfo) -> Result<&[u8], GgufError> {
        let data = self.data();
        let start = usize::try_from(tensor.offset()).map_err(|_| GgufError::Overflow {
            what: "offset do tensor",
        })?;
        let size = usize::try_from(tensor.byte_size()).map_err(|_| GgufError::Overflow {
            what: "tamanho do tensor",
        })?;
        let end = start.checked_add(size).ok_or(GgufError::Overflow {
            what: "fim dos dados do tensor",
        })?;
        data.get(start..end)
            .ok_or_else(|| GgufError::TensorOutOfBounds {
                name: tensor.name().to_owned(),
                offset: tensor.offset(),
                size: tensor.byte_size(),
                data_len: data.len() as u64,
            })
    }
}
