//! Cache opcional de repack Q4_K para especialistas roteados usados no decode.
//!
//! Fica separado do orçamento de repack da carga (que é fechado em
//! `preload_linear_weights`). O limite vem de `LOBSTER_QWEN4_EXPERT_CACHE_MB`
//! e `0`/ausente mantém o cache desligado.

use std::sync::Arc;

use lobster_core_tensor::Tensor;

use crate::pool::SpinPool;
use crate::repack_budget::RepackBudget;
use crate::repack_cache::{RepackCache, RepackedQ4K};

/// Cache limitado de pesos Q4_K repackados sob demanda.
pub(crate) struct ExpertCache {
    cache: RepackCache,
    limit: usize,
}

impl ExpertCache {
    /// Cria o cache conforme `LOBSTER_QWEN4_EXPERT_CACHE_MB`.
    pub(crate) fn from_env() -> Self {
        let mib = std::env::var("LOBSTER_QWEN4_EXPERT_CACHE_MB")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let limit = usize::try_from(mib.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX);
        Self::with_limit(limit)
    }

    /// Cria o cache com limite explícito em bytes.
    pub(crate) fn with_limit(limit: usize) -> Self {
        let budget = Arc::new(RepackBudget::with_limit(limit));
        Self {
            cache: RepackCache::new(budget),
            limit,
        }
    }

    /// Devolve o peso Q4_K repackado, preparando-o sob demanda dentro do limite.
    pub(crate) fn q4k(&self, weight: &Tensor, pool: Option<&SpinPool>) -> Option<Arc<RepackedQ4K>> {
        if self.limit == 0 {
            return None;
        }
        self.cache.get_or_repack(weight, pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lobster_core_quant::q4_k;
    use lobster_core_tensor::{DType, Shape};

    fn weight(seed: u64, rows: usize, cols: usize) -> Tensor {
        let mut state = seed;
        let values: Vec<f32> = (0..rows * cols)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
                (unit * 2.0 - 1.0) * 0.2
            })
            .collect();
        let mut data = vec![0u8; rows * cols / q4_k::BLOCK_VALUES * q4_k::BLOCK_BYTES];
        q4_k::quantize_row(&values, &mut data).expect("quantizar Q4_K");
        Tensor::from_quantized(DType::Q4_K, Shape::new(vec![rows, cols]), data).expect("peso")
    }

    #[test]
    fn cache_respeita_limite_e_reutiliza_repack() {
        let weight = weight(0x701, 8, 256);
        let bytes = weight.as_bytes().expect("bytes").len();
        let disabled = ExpertCache::with_limit(0);
        assert!(disabled.q4k(&weight, None).is_none());

        let cache = ExpertCache::with_limit(bytes);
        let first = cache.q4k(&weight, None).expect("primeiro repack");
        let second = cache.q4k(&weight, None).expect("cache hit");
        assert!(Arc::ptr_eq(&first, &second));

        let tight = ExpertCache::with_limit(bytes.saturating_sub(1));
        assert!(tight.q4k(&weight, None).is_none());
    }
}
