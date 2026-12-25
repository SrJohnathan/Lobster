//! Cache de pesos Q4_K repackados em 8×8 para os kernels AVX2.
//!
//! O cache é indexado pelo identificador de conteúdo do tensor (estável para
//! tensores quantizados) e guarda uma única cópia repackada por peso. O tensor
//! original continua no mmap do GGUF e não é lido de novo depois do repack.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use lobster_core_quant::q4_k;
use lobster_core_tensor::{DType, Tensor};

use crate::q4_k_8x8;

/// Peso Q4_K repackado no layout 8×8, com a mesma quantidade de bytes do
/// original (`rows * cols / 256 * 144`).
pub(crate) struct RepackedQ4K {
    rows: usize,
    cols: usize,
    data: Vec<u8>,
}

impl RepackedQ4K {
    /// Quantidade de linhas da matriz original.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Quantidade de colunas da matriz original.
    pub(crate) fn columns(&self) -> usize {
        self.cols
    }

    /// Quantidade de grupos de 8 linhas.
    pub(crate) fn row_groups(&self) -> usize {
        self.rows / q4_k_8x8::GROUP_ROWS
    }

    /// Quantidade de blocos Q4_K por linha (colunas / 256).
    pub(crate) fn blocks_per_row(&self) -> usize {
        self.cols / q4_k::BLOCK_VALUES
    }

    /// Bytes do grupo `group` (8 linhas × todas as colunas), contíguos.
    pub(crate) fn group(&self, group: usize) -> &[u8] {
        let blocks = self.blocks_per_row();
        let len = blocks * q4_k_8x8::GROUP_BYTES;
        let start = group * len;
        &self.data[start..start + len]
    }

    /// Bytes ocupados em RAM pelo peso repackado.
    pub(crate) fn bytes(&self) -> usize {
        self.data.len()
    }
}

/// Cache de pesos Q4_K repackados, seguro para uso concorrente.
pub(crate) struct RepackCache {
    inner: Mutex<HashMap<u64, Arc<RepackedQ4K>>>,
}

impl RepackCache {
    /// Cria um cache vazio.
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }

    /// Retorna o peso repackado de `weight`, repackando na primeira chamada.
    ///
    /// Retorna `None` para tipo diferente de Q4_K, forma inelegível (linhas
    /// não múltiplas de 8 ou colunas não múltiplas de 256) ou bytes inválidos.
    pub(crate) fn get_or_repack(&self, weight: &Tensor) -> Option<Arc<RepackedQ4K>> {
        if weight.dtype() != DType::Q4_K {
            return None;
        }
        let dims = weight.shape().dims();
        if dims.len() != 2 {
            return None;
        }
        let (rows, cols) = (dims[0], dims[1]);
        let key = weight.content_id();
        {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.get(&key) {
                return Some(Arc::clone(entry));
            }
        }
        let data = weight.as_bytes()?;
        let repacked = q4_k_8x8::repack(data, rows, cols)?;
        let entry = Arc::new(RepackedQ4K {
            rows,
            cols,
            data: repacked,
        });
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, Arc::clone(&entry));
        Some(entry)
    }

    /// Quantidade de pesos repackados e bytes de RAM ocupados por eles.
    pub(crate) fn stats(&self) -> (usize, usize) {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bytes = guard.values().map(|entry| entry.bytes()).sum();
        (guard.len(), bytes)
    }
}
