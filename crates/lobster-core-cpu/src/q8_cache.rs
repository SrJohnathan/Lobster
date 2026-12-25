//! Cache de quantização Q8_K das ativações para reutilização entre Q/K/V.

use std::sync::{Arc, Mutex};

use lobster_core_tensor::{DType, Tensor};

use crate::ops_quant::{activations, use_q8k_kernel};
use crate::q8k::{self, BlockQ8K};

/// Identidade da última ativação quantizada.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    content_id: u64,
    dtype: DType,
    batch: usize,
    cols: usize,
}

struct Entry {
    key: Key,
    blocks: Arc<Vec<BlockQ8K>>,
}

/// Cache de uma entrada para os blocos Q8_K da ativação atual.
pub(crate) struct Q8Cache {
    inner: Mutex<Option<Entry>>,
}

impl Q8Cache {
    /// Cria um cache vazio.
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(None),
        }
    }

    /// Retorna os blocos Q8_K de `input`, quantizando uma única vez por
    /// identidade de conteúdo/tipo/forma.
    ///
    /// Retorna `None` quando o formato não usa o kernel Q8_K (Q8_0/Q4_0 ou CPU
    /// sem AVX2/FMA).
    pub(crate) fn blocks(
        &self,
        input: &Tensor,
        dtype: DType,
        batch: usize,
        cols: usize,
    ) -> Option<Arc<Vec<BlockQ8K>>> {
        if !use_q8k_kernel(dtype) {
            return None;
        }
        let key = Key {
            content_id: input.content_id(),
            dtype,
            batch,
            cols,
        };
        {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.as_ref()
                && entry.key == key
            {
                return Some(Arc::clone(&entry.blocks));
            }
        }
        let (owned, borrowed) = activations(input);
        let x = borrowed.unwrap_or(&owned);
        let mut blocks = Vec::with_capacity(batch * (cols / 256));
        for token in 0..batch {
            let start = token * cols;
            q8k::quantize_row_into(&x[start..start + cols], &mut blocks);
        }
        let blocks = Arc::new(blocks);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(Entry {
            key,
            blocks: Arc::clone(&blocks),
        });
        Some(blocks)
    }
}
