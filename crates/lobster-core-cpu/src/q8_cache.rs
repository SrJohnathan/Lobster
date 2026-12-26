//! Cache de quantização Q8_K das ativações para reutilização entre Q/K/V.

use std::sync::{Arc, Mutex};

use lobster_core_tensor::{DType, Tensor};

use crate::ops_quant::{activations, use_q8k_kernel};
use crate::pool::SpinPool;
use crate::q8k::{self, BlockQ8K};
use crate::shared_ptr::SharedPtr;

/// Elementos mínimos para distribuir a quantização entre os workers do pool.
///
/// Abaixo disso o custo de acordar o pool domina a quantização de um lote
/// pequeno; em 64×1536 (98 mil elementos) o paralelo já reduz a latência.
const PARALLEL_Q8_MIN_ELEMENTS: usize = 32_768;

/// Identidade da última ativação quantizada.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    content_id: u64,
    dtype: DType,
    batch: usize,
    cols: usize,
    unsigned_q8: bool,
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
    /// identidade de conteúdo/tipo/forma/codificação.
    ///
    /// Com `unsigned_q8`, os quants são gravados deslocados para `u8`
    /// (`q + 128`), como exigido pelos kernels Q6_K repackados. Quando há
    /// `pool` e o lote é grande o bastante, os tokens são quantizados em
    /// paralelo em faixas disjuntas. Retorna `None` quando o formato não usa o
    /// kernel Q8_K (Q8_0/Q4_0 ou CPU sem AVX2/FMA).
    pub(crate) fn blocks(
        &self,
        input: &Tensor,
        dtype: DType,
        batch: usize,
        cols: usize,
        unsigned_q8: bool,
        pool: Option<&SpinPool>,
    ) -> Option<Arc<Vec<BlockQ8K>>> {
        if !use_q8k_kernel(dtype) {
            return None;
        }
        let key = Key {
            content_id: input.content_id(),
            dtype,
            batch,
            cols,
            unsigned_q8,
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
        let blocks_per_token = cols / 256;
        let total = batch * blocks_per_token;
        let blocks = match pool.filter(|pool| {
            pool.threads() > 1
                && batch >= pool.threads()
                && batch.saturating_mul(cols) >= PARALLEL_Q8_MIN_ELEMENTS
        }) {
            Some(pool) => {
                let mut slots: Vec<std::mem::MaybeUninit<BlockQ8K>> = Vec::with_capacity(total);
                // SAFETY: `MaybeUninit` aceita elementos não inicializados.
                unsafe { slots.set_len(total) };
                let base = SharedPtr::new(slots.as_mut_ptr().cast::<BlockQ8K>());
                pool.for_each_range(batch, |range| {
                    for token in range {
                        let row = &x[token * cols..(token + 1) * cols];
                        // SAFETY: cada worker escreve apenas nos blocos do seu
                        // token, dentro de `total`; a entrada é somente leitura.
                        let dst =
                            unsafe { base.slice_mut(token * blocks_per_token, blocks_per_token) };
                        q8k::quantize_into_encoded(row, dst, unsigned_q8);
                    }
                });
                let capacity = slots.capacity();
                let pointer = slots.as_mut_ptr().cast::<BlockQ8K>();
                std::mem::forget(slots);
                // SAFETY: `for_each_range(batch, ...)` cobriu todos os tokens e
                // cada um gravou seus `blocks_per_token` blocos; a capacidade
                // vem do mesmo buffer original.
                unsafe { Vec::from_raw_parts(pointer, total, capacity) }
            }
            None => {
                let mut blocks = Vec::with_capacity(total);
                for token in 0..batch {
                    let row = &x[token * cols..(token + 1) * cols];
                    if unsigned_q8 {
                        q8k::quantize_row_unsigned_into(row, &mut blocks);
                    } else {
                        q8k::quantize_row_into(row, &mut blocks);
                    }
                }
                blocks
            }
        };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::SpinPool;
    use lobster_core_tensor::{DType, Shape, Tensor};

    fn values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
                unit * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn quantizacao_paralela_concorda_com_serial() {
        let (batch, cols) = (16usize, 2048usize);
        let input = Tensor::from_f32(Shape::new(vec![batch, cols]), values(batch * cols, 0x8A8A))
            .expect("entrada");
        let pool = SpinPool::new(4).expect("pool");
        for unsigned_q8 in [false, true] {
            let serial = Q8Cache::new()
                .blocks(&input, DType::Q4_K, batch, cols, unsigned_q8, None)
                .expect("serial");
            let parallel = Q8Cache::new()
                .blocks(&input, DType::Q4_K, batch, cols, unsigned_q8, Some(&pool))
                .expect("paralelo");
            assert_eq!(serial.len(), parallel.len());
            for (index, (a, b)) in serial.iter().zip(parallel.iter()).enumerate() {
                assert_eq!(a.d.to_bits(), b.d.to_bits(), "bloco {index} escala");
                assert_eq!(a.qs, b.qs, "bloco {index} quants");
                assert_eq!(a.bsums, b.bsums, "bloco {index} bsums");
            }
        }
    }
}
