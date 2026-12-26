//! Cache de pesos Q6_K repackados no layout 8×8 expandido.
//!
//! Compartilha o [`RepackBudget`] com os repacks Q4_K e Q8_0. O tensor
//! original permanece no mmap; a cópia repackada é criada na primeira chamada
//! elegível e reutilizada nas inferências seguintes.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use lobster_core_quant::q6_k;
use lobster_core_tensor::{DType, Tensor};

use crate::pool::SpinPool;
use crate::q6_k_8x8;
use crate::repack_budget::RepackBudget;

/// Peso Q6_K repackado no layout 8×8 expandido.
pub(crate) struct RepackedQ6K {
    rows: usize,
    cols: usize,
    data: Vec<u8>,
}

impl RepackedQ6K {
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
        self.rows / q6_k_8x8::GROUP_ROWS
    }

    /// Quantidade de blocos Q6_K por linha (colunas / 256).
    pub(crate) fn blocks_per_row(&self) -> usize {
        self.cols / q6_k::BLOCK_VALUES
    }

    /// Bytes do grupo `group` (8 linhas × todas as colunas), contíguos.
    pub(crate) fn group(&self, group: usize) -> &[u8] {
        let blocks = self.blocks_per_row();
        let len = blocks * q6_k_8x8::BLOCK_BYTES;
        let start = group * len;
        &self.data[start..start + len]
    }

    /// Bytes ocupados em RAM pelo peso repackado.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.data.len()
    }
}

/// Indica se o repack Q6_K está habilitado por configuração.
///
/// `LOBSTER_Q6_K_REPACK=0` desliga só o repack Q6_K, mantendo Q4_K e Q8_0,
/// para comparação A/B e diagnóstico.
fn q6k_repack_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("LOBSTER_Q6_K_REPACK").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Cache de pesos Q6_K repackados, seguro para uso concorrente.
pub(crate) struct Q6KRepackCache {
    inner: Mutex<HashMap<u64, Arc<RepackedQ6K>>>,
    budget: Arc<RepackBudget>,
}

impl Q6KRepackCache {
    /// Cria um cache vazio ligado ao orçamento compartilhado de repack.
    ///
    /// O repack Q6_K pode ser desligado com `LOBSTER_Q6_K_REPACK=0`.
    pub(crate) fn new(budget: Arc<RepackBudget>) -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
            budget,
        }
    }

    /// Bytes da cópia repackada quando o peso é elegível ao layout 8×8.
    pub(crate) fn eligible_bytes(&self, weight: &Tensor) -> Option<usize> {
        if !q6k_repack_enabled() || weight.dtype() != DType::Q6_K {
            return None;
        }
        let dims = weight.shape().dims();
        if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
            return None;
        }
        q6_k_8x8::repacked_bytes(dims[0], dims[1])
    }

    /// Retorna o peso repackado de `weight`, repackando na primeira chamada.
    ///
    /// Com `pool`, tensores grandes são repackados em paralelo pelos grupos
    /// de 8 linhas. Retorna `None` para tipo diferente de Q6_K, forma
    /// inelegível (linhas não múltiplas de 8 ou colunas não múltiplas de 256),
    /// bytes inválidos ou quando o orçamento de memória não permite a cópia.
    pub(crate) fn get_or_repack(
        &self,
        weight: &Tensor,
        pool: Option<&SpinPool>,
    ) -> Option<Arc<RepackedQ6K>> {
        let bytes = self.eligible_bytes(weight)?;
        let dims = weight.shape().dims();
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
        if !self.budget.try_reserve(bytes) {
            return None;
        }
        let Some(data) = weight.as_bytes() else {
            self.budget.release(bytes);
            return None;
        };
        let Some(repacked) = q6_k_8x8::repack_with_pool(data, rows, cols, pool) else {
            self.budget.release(bytes);
            return None;
        };
        let entry = Arc::new(RepackedQ6K {
            rows,
            cols,
            data: repacked,
        });
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Outro chamador pode ter inserido o mesmo peso durante o repack.
        if let Some(existing) = guard.get(&key) {
            self.budget.release(bytes);
            return Some(Arc::clone(existing));
        }
        guard.insert(key, Arc::clone(&entry));
        Some(entry)
    }

    /// Indica se o peso já tem cópia repackada no cache.
    pub(crate) fn is_cached(&self, weight: &Tensor) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&weight.content_id())
    }

    /// Quantidade de pesos Q6_K repackados no cache.
    pub(crate) fn weights_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lobster_core_tensor::Shape;

    fn weight(seed: u8, rows: usize, cols: usize) -> Tensor {
        let raw: Vec<f32> = (0..rows * cols)
            .map(|i| (((i as u32 * 37 + u32::from(seed) * 11) % 43) as f32 - 21.0) / 23.0)
            .collect();
        let blocks = cols / q6_k::BLOCK_VALUES;
        let row_bytes = blocks * q6_k::BLOCK_BYTES;
        let mut bytes = vec![0u8; rows * row_bytes];
        for row in 0..rows {
            let start = row * cols;
            let out = row * row_bytes;
            q6_k::quantize_row(&raw[start..start + cols], &mut bytes[out..out + row_bytes])
                .expect("quantizar Q6_K");
        }
        Tensor::from_quantized(DType::Q6_K, Shape::new(vec![rows, cols]), bytes).expect("peso")
    }

    #[test]
    fn respeita_orcamento_e_forma_no_repack_q6_k() {
        // 16 × 256 Q6_K = 2 blocos repackados de 2224 bytes.
        let expected = 2 * q6_k_8x8::BLOCK_BYTES;
        let tight_budget = Arc::new(RepackBudget::with_limit(expected - 1));
        let tight = Q6KRepackCache::new(tight_budget);
        let first = weight(1, 16, 256);
        assert_eq!(tight.eligible_bytes(&first), Some(expected));
        assert!(tight.get_or_repack(&first, None).is_none());

        let budget = Arc::new(RepackBudget::with_limit(expected));
        let cache = Q6KRepackCache::new(Arc::clone(&budget));
        let packed = cache.get_or_repack(&first, None).expect("peso Q6_K");
        assert_eq!(packed.bytes(), expected);
        assert_eq!(packed.group(0).len(), q6_k_8x8::BLOCK_BYTES);
        assert_eq!(budget.used(), expected);
        assert!(cache.get_or_repack(&first, None).is_some());
        assert_eq!(cache.weights_count(), 1);
        let odd = weight(2, 12, 256);
        assert!(cache.eligible_bytes(&odd).is_none());
    }
}
