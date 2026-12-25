//! Estrutura e configuração do backend CPU (pool de threads opcional).

use std::fmt;
use std::sync::Arc;

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, Tensor};

use crate::pool::SpinPool;
use crate::q8_cache::Q8Cache;
use crate::repack_cache::{RepackCache, RepackedQ4K};

/// Trabalho mínimo (`linhas * colunas * lote`) para acionar o caminho paralelo.
///
/// Medido em `i5-13400F`: matrizes pequenas (ex.: 256×2048 ≈ 0,5M de pesos)
/// gastam mais com a sincronização do pool (~70 µs) do que ganham; a partir de
/// ~3M de operações o ganho já compensa e em 5632×2048 o paralelo é ~2× mais rápido.
pub(crate) const PARALLEL_MIN_WORK: usize = 3_000_000;

/// Contagem de pesos Q4_K repackados em 8×8 e bytes de RAM ocupados por eles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepackStats {
    /// Quantidade de pesos repackados mantidos no cache.
    pub weights: usize,
    /// Bytes de RAM ocupados pelas cópias repackadas.
    pub bytes: usize,
}

/// Backend CPU escalar com pool de threads opcional.
///
/// O caminho padrão (`threads = 1`) é o escalar de referência, sem threads. Com
/// `with_threads(n)`, as operações de matriz distribuem linhas em um pool
/// persistente com espera ativa curta; os kernels SIMD são selecionados em
/// tempo de execução quando disponíveis e os pesos Q4_K são repackados em 8×8.
#[derive(Clone)]
pub struct CpuBackend {
    threads: usize,
    pool: Option<Arc<SpinPool>>,
    q8_cache: Arc<Q8Cache>,
    repack_cache: Arc<RepackCache>,
}

impl CpuBackend {
    /// Cria um backend com o número de threads informado (mínimo 1).
    ///
    /// # Errors
    ///
    /// Retorna [`BackendError::ThreadPoolFailed`] se o pool não puder ser criado.
    pub fn with_threads(threads: usize) -> Result<Self, BackendError> {
        let threads = threads.max(1);
        if threads == 1 {
            return Ok(Self {
                threads: 1,
                pool: None,
                q8_cache: Arc::new(Q8Cache::new()),
                repack_cache: Arc::new(RepackCache::new()),
            });
        }
        let pool = SpinPool::new(threads)?;
        Ok(Self {
            threads,
            pool: Some(Arc::new(pool)),
            q8_cache: Arc::new(Q8Cache::new()),
            repack_cache: Arc::new(RepackCache::new()),
        })
    }

    /// Retorna os blocos Q8_K em cache para a ativação atual.
    pub(crate) fn q8_blocks(
        &self,
        input: &Tensor,
        dtype: DType,
        batch: usize,
        cols: usize,
    ) -> Option<Arc<Vec<crate::q8k::BlockQ8K>>> {
        self.q8_cache.blocks(input, dtype, batch, cols)
    }

    /// Retorna o peso Q4_K repackado em 8×8, quando o kernel AVX2 está
    /// disponível e a forma do tensor é elegível.
    pub(crate) fn repacked_q4k(&self, weight: &Tensor) -> Option<Arc<RepackedQ4K>> {
        if !repack_available() {
            return None;
        }
        self.repack_cache.get_or_repack(weight)
    }

    /// Estatísticas do repack de pesos em 8×8 (RAM ocupada pela cópia).
    #[must_use]
    pub fn repack_stats(&self) -> RepackStats {
        let (weights, bytes) = self.repack_cache.stats();
        RepackStats { weights, bytes }
    }

    /// Número de threads configurado.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Pool de threads, quando configurado com mais de uma thread.
    pub(crate) fn pool(&self) -> Option<&SpinPool> {
        self.pool.as_deref()
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self {
            threads: 1,
            pool: None,
            q8_cache: Arc::new(Q8Cache::new()),
            repack_cache: Arc::new(RepackCache::new()),
        }
    }
}

impl fmt::Debug for CpuBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuBackend")
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

/// Indica se o repack 8×8 pode ser usado nesta CPU (AVX2+FMA em `x86_64`).
#[cfg(target_arch = "x86_64")]
pub(crate) fn repack_available() -> bool {
    crate::simd_avx2::available()
}

/// Em outras arquiteturas o repack 8×8 não é compilado.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn repack_available() -> bool {
    false
}

/// Indica se o tamanho da matriz justifica o caminho paralelo.
pub(crate) fn parallel_worth(rows: usize, cols: usize) -> bool {
    rows >= 2 && rows.saturating_mul(cols) >= PARALLEL_MIN_WORK
}
