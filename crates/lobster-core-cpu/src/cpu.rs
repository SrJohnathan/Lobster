//! Estrutura e configuração do backend CPU (pool de threads opcional).

use std::fmt;
use std::sync::Arc;

use lobster_core_backend::BackendError;
use rayon::ThreadPool;

/// Trabalho mínimo (`linhas * colunas * lote`) para acionar o caminho paralelo.
///
/// Medido em `i5-13400F`: matrizes pequenas (ex.: 256×2048 ≈ 0,5M de pesos)
/// gastam mais com a sincronização do pool (~70 µs) do que ganham; a partir de
/// ~3M de operações o ganho já compensa e em 5632×2048 o paralelo é ~2× mais rápido.
pub(crate) const PARALLEL_MIN_WORK: usize = 3_000_000;

/// Backend CPU escalar com pool de threads opcional.
///
/// O caminho padrão (`threads = 1`) é o escalar de referência, sem SIMD nem
/// threads. Com `with_threads(n)`, as operações de matriz distribuem linhas em
/// um pool persistente do Rayon; os kernels SIMD são selecionados em tempo de
/// execução quando disponíveis.
#[derive(Clone)]
pub struct CpuBackend {
    threads: usize,
    pool: Option<Arc<ThreadPool>>,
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
            });
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("lobster-worker-{index}"))
            .build()
            .map_err(|_| BackendError::ThreadPoolFailed { threads })?;
        Ok(Self {
            threads,
            pool: Some(Arc::new(pool)),
        })
    }

    /// Número de threads configurado.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Pool de threads, quando configurado com mais de uma thread.
    pub(crate) fn pool(&self) -> Option<&ThreadPool> {
        self.pool.as_deref()
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self {
            threads: 1,
            pool: None,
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

/// Indica se o tamanho da matriz justifica o caminho paralelo.
pub(crate) fn parallel_worth(rows: usize, cols: usize) -> bool {
    rows >= 2 && rows.saturating_mul(cols) >= PARALLEL_MIN_WORK
}
