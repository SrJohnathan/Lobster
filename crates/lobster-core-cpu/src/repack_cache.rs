//! Cache de pesos Q4_K repackados em 8×8 para os kernels AVX2.
//!
//! O cache é indexado pelo identificador de conteúdo do tensor (estável para
//! tensores quantizados) e guarda uma única cópia repackada por peso. O tensor
//! original continua no mmap do GGUF e não é lido de novo depois do repack.
//! A reserva de memória usa o [`RepackBudget`] compartilhado com Q6_K e Q8_0.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use lobster_core_quant::q4_k;
use lobster_core_tensor::{DType, Tensor};

use crate::pool::SpinPool;
use crate::q4_k_8x8;
use crate::repack_budget::RepackBudget;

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
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.data.len()
    }
}

/// Indica se o repack Q4_K está habilitado por configuração.
///
/// `LOBSTER_Q4_K_REPACK=0` desliga só o repack Q4_K, mantendo Q6_K e Q8_0,
/// para comparação A/B e diagnóstico.
pub(crate) fn q4k_repack_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("LOBSTER_Q4_K_REPACK").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Cache de pesos Q4_K repackados, seguro para uso concorrente.
pub(crate) struct RepackCache {
    inner: Mutex<HashMap<u64, Arc<RepackedQ4K>>>,
    budget: Arc<RepackBudget>,
}

impl RepackCache {
    /// Cria um cache vazio ligado ao orçamento compartilhado de repack.
    ///
    /// O repack Q4_K pode ser desligado com `LOBSTER_Q4_K_REPACK=0`.
    pub(crate) fn new(budget: Arc<RepackBudget>) -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
            budget,
        }
    }

    /// Bytes da cópia repackada quando o peso é elegível ao layout 8×8.
    pub(crate) fn eligible_bytes(&self, weight: &Tensor) -> Option<usize> {
        if !q4k_repack_enabled() || weight.dtype() != DType::Q4_K {
            return None;
        }
        let dims = weight.shape().dims();
        if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
            return None;
        }
        q4_k_8x8::repacked_bytes(dims[0], dims[1])
    }

    /// Retorna o peso repackado de `weight`, repackando na primeira chamada.
    ///
    /// Com `pool`, tensores grandes são repackados em paralelo pelos grupos
    /// de 8 linhas. Retorna `None` para tipo diferente de Q4_K, forma
    /// inelegível (linhas não múltiplas de 8 ou colunas não múltiplas de 256),
    /// bytes inválidos ou quando o orçamento de memória não permite a cópia.
    pub(crate) fn get_or_repack(
        &self,
        weight: &Tensor,
        pool: Option<&SpinPool>,
    ) -> Option<Arc<RepackedQ4K>> {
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
        let Some(repacked) = q4_k_8x8::repack_with_pool(data, rows, cols, pool) else {
            self.budget.release(bytes);
            return None;
        };
        let entry = Arc::new(RepackedQ4K {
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

    /// Quantidade de pesos Q4_K repackados no cache.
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
        let blocks = cols / q4_k::BLOCK_VALUES;
        let row_bytes = blocks * q4_k::BLOCK_BYTES;
        let mut bytes = vec![0u8; rows * row_bytes];
        for row in 0..rows {
            let start = row * cols;
            let out = row * row_bytes;
            q4_k::quantize_row(&raw[start..start + cols], &mut bytes[out..out + row_bytes])
                .expect("quantizar Q4_K");
        }
        Tensor::from_quantized(DType::Q4_K, Shape::new(vec![rows, cols]), bytes).expect("peso")
    }

    #[test]
    fn respeita_orcamento_compartilhado_e_bloqueio() {
        if !crate::cpu::repack_available() {
            return;
        }
        // 16 × 256 Q4_K = 2304 bytes repackados por peso.
        let budget = Arc::new(RepackBudget::with_limit(3000));
        let cache = RepackCache::new(Arc::clone(&budget));
        let first = weight(1, 16, 256);
        let second = weight(2, 16, 256);
        assert_eq!(cache.eligible_bytes(&first), Some(2304));
        let packed = cache.get_or_repack(&first, None).expect("primeiro peso");
        assert_eq!(packed.bytes(), 2304);
        assert_eq!(budget.used(), 2304);
        // O segundo peso não cabe no que resta do orçamento.
        assert!(cache.get_or_repack(&second, None).is_none());
        assert_eq!(budget.used(), 2304);
        assert_eq!(cache.weights_count(), 1);
        // O mesmo tensor vem do cache sem nova reserva.
        assert!(cache.get_or_repack(&first, None).is_some());
        assert_eq!(budget.used(), 2304);

        // Bloqueio impede qualquer repack posterior, mesmo com folga.
        let denied_budget = Arc::new(RepackBudget::with_limit(1 << 20));
        denied_budget.deny();
        let denied = RepackCache::new(denied_budget);
        assert!(denied.get_or_repack(&first, None).is_none());

        // Formas inelegíveis não entram no orçamento.
        let odd = weight(3, 12, 256);
        assert!(cache.eligible_bytes(&odd).is_none());
    }
}
