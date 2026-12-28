//! Estrutura e configuração do backend CPU (pool de threads opcional).

use std::fmt;
use std::sync::Arc;

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, Tensor};

use crate::pool::SpinPool;
use crate::q6_k_8x8_cache::{Q6KRepackCache, RepackedQ6K};
use crate::q8_cache::{Q8Cache, Q8CacheStats};
use crate::repack_budget::{RepackBudget, RepackStatus};
use crate::repack_cache::{RepackCache, RepackedQ4K};
use crate::repacked::RepackedWeight;

/// Trabalho mínimo (`linhas * colunas * lote`) para acionar o caminho paralelo.
///
/// Trabalho mínimo (linhas × colunas) para um `mat_vec` quantizado usar o
/// pool.
///
/// Medido em `i5-13400F`: matrizes pequenas (ex.: 256×2048 ≈ 0,5M de pesos)
/// gastam mais com a sincronização do pool (~70 µs) do que ganham, e em
/// 5632×2048 o paralelo é ~2× mais rápido. Em 1,5M os produtos pequenos do
/// Qwen4 (HC `down`/`up` de 260×8192 e 8192×256) já entram no caminho
/// paralelo, sem paralelizar os vetoriais minúsculos (beta/alpha, router).
pub(crate) const PARALLEL_MIN_WORK: usize = 1_500_000;

/// Estatísticas dos repacks de pesos em 8×8 (Q4_K, Q6_K e Q8_0) e do orçamento.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepackStats {
    /// Quantidade de pesos repackados mantidos no cache (Q4_K + Q6_K + Q8_0).
    pub weights: usize,
    /// Bytes de RAM ocupados pelas cópias repackadas.
    pub bytes: usize,
    /// Limite do orçamento compartilhado em bytes.
    pub limit: usize,
    /// Resultado da decisão registrada na carga (`Pending` se não houve carga).
    pub status: RepackStatus,
}

/// Backend CPU escalar com pool de threads opcional.
///
/// O caminho padrão (`threads = 1`) é o escalar de referência, sem threads. Com
/// `with_threads(n)`, as operações de matriz distribuem linhas em um pool
/// persistente com espera ativa curta; os kernels SIMD são selecionados em
/// tempo de execução quando disponíveis e os pesos Q4_K/Q6_K/Q8_0 são
/// repackados em 8×8 dentro de um orçamento único de memória.
#[derive(Clone)]
pub struct CpuBackend {
    threads: usize,
    pool: Option<Arc<SpinPool>>,
    q8_cache: Arc<Q8Cache>,
    #[cfg(target_arch = "x86_64")]
    q8_0_cache: Arc<crate::q8_0_int::Cache>,
    repack_cache: Arc<RepackCache>,
    q6_repack_cache: Arc<Q6KRepackCache>,
    repack_budget: Arc<RepackBudget>,
    expert_cache: Arc<crate::expert_cache::ExpertCache>,
}

impl CpuBackend {
    /// Cria um backend com o número de threads informado (mínimo 1).
    ///
    /// # Errors
    ///
    /// Retorna [`BackendError::ThreadPoolFailed`] se o pool não puder ser criado.
    pub fn with_threads(threads: usize) -> Result<Self, BackendError> {
        let threads = threads.max(1);
        let pool = if threads == 1 {
            None
        } else {
            Some(Arc::new(SpinPool::new(threads)?))
        };
        Ok(Self::with_pool(threads, pool, RepackBudget::from_env()))
    }

    /// Cria um backend com threads e um orçamento explícito de repack em bytes.
    ///
    /// O limite vale para as cópias Q4_K, Q6_K e Q8_0 somadas; é útil para
    /// embutir o backend com um teto próprio ou em testes de orçamento.
    ///
    /// # Errors
    ///
    /// Retorna [`BackendError::ThreadPoolFailed`] se o pool não puder ser criado.
    pub fn with_repack_limit(threads: usize, limit: usize) -> Result<Self, BackendError> {
        let threads = threads.max(1);
        let pool = if threads == 1 {
            None
        } else {
            Some(Arc::new(SpinPool::new(threads)?))
        };
        Ok(Self::with_pool(
            threads,
            pool,
            RepackBudget::with_limit(limit),
        ))
    }

    // Monta o backend compartilhando o mesmo orçamento entre Q4_K, Q6_K e Q8_0.
    fn with_pool(threads: usize, pool: Option<Arc<SpinPool>>, budget: RepackBudget) -> Self {
        let budget = Arc::new(budget);
        Self {
            threads,
            pool,
            q8_cache: Arc::new(Q8Cache::new()),
            #[cfg(target_arch = "x86_64")]
            q8_0_cache: Arc::new(crate::q8_0_int::Cache::new(Arc::clone(&budget))),
            repack_cache: Arc::new(RepackCache::new(Arc::clone(&budget))),
            q6_repack_cache: Arc::new(Q6KRepackCache::new(Arc::clone(&budget))),
            repack_budget: budget,
            expert_cache: Arc::new(crate::expert_cache::ExpertCache::from_env()),
        }
    }

    /// Retorna os blocos Q8_K em cache para a ativação atual.
    ///
    /// `unsigned_q8` seleciona a codificação com quants deslocados para `u8`,
    /// usada pelos kernels Q6_K repackados.
    pub(crate) fn q8_blocks(
        &self,
        input: &Tensor,
        dtype: DType,
        batch: usize,
        cols: usize,
        unsigned_q8: bool,
    ) -> Option<Arc<Vec<crate::q8k::BlockQ8K>>> {
        self.q8_cache
            .blocks(input, dtype, batch, cols, unsigned_q8, self.pool.as_deref())
    }

    /// Estatísticas do cache Q8_K (hits, misses e tempo de quantização).
    ///
    /// Contadores são sempre acumulados; os tempos de quantização/derivação
    /// só são medidos com `LOBSTER_Q8_CACHE_PROFILE=1`.
    #[must_use]
    pub fn q8_cache_stats(&self) -> Q8CacheStats {
        self.q8_cache.stats()
    }

    /// Zera as estatísticas do cache Q8_K.
    pub fn reset_q8_cache_stats(&self) {
        self.q8_cache.reset_stats();
    }

    /// Prepara ativações Q8_0 para o caminho inteiro.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn q8_0_blocks(
        &self,
        input: &Tensor,
        batch: usize,
        cols: usize,
    ) -> Option<Arc<Vec<crate::q8_0_int::Block>>> {
        self.q8_0_cache.blocks(input, batch, cols)
    }

    /// Retorna a cópia repackada Q8_0 (8×8), preparando-a na primeira chamada
    /// com o pool do backend quando disponível.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn q8_0_packed(&self, weight: &Tensor) -> Option<Arc<crate::q8_0_int::Packed>> {
        self.q8_0_cache.packed(weight, self.pool())
    }

    /// Bytes da cópia repackada Q8_0 quando o peso é elegível ao layout 8×8.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn q8_0_repack_bytes(&self, weight: &Tensor) -> Option<usize> {
        self.q8_0_cache.eligible_bytes(weight)
    }

    /// Indica se o peso Q8_0 já está repackado no cache.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn q8_0_repack_cached(&self, weight: &Tensor) -> bool {
        self.q8_0_cache.is_cached(weight)
    }

    /// Retorna o peso Q4_K repackado em 8×8, quando o kernel AVX2 está
    /// disponível e a forma do tensor é elegível.
    pub(crate) fn repacked_q4k(&self, weight: &Tensor) -> Option<Arc<RepackedQ4K>> {
        if !repack_available() {
            return None;
        }
        self.repack_cache.get_or_repack(weight, self.pool())
    }

    /// Repack Q4_K sob demanda dentro do cache de especialistas (decode).
    pub(crate) fn expert_q4k(&self, weight: &Tensor) -> Option<Arc<RepackedQ4K>> {
        if !repack_available() {
            return None;
        }
        self.expert_cache.q4k(weight, self.pool())
    }

    /// Bytes da cópia repackada Q4_K quando o peso é elegível ao layout 8×8.
    pub(crate) fn repacked_q4k_bytes(&self, weight: &Tensor) -> Option<usize> {
        if !repack_available() {
            return None;
        }
        self.repack_cache.eligible_bytes(weight)
    }

    /// Indica se o peso Q4_K já está repackado no cache.
    pub(crate) fn repacked_q4k_cached(&self, weight: &Tensor) -> bool {
        self.repack_cache.is_cached(weight)
    }

    /// Retorna o peso Q6_K repackado em 8×8, quando o kernel AVX2 está
    /// disponível e a forma do tensor é elegível.
    pub(crate) fn repacked_q6k(&self, weight: &Tensor) -> Option<Arc<RepackedQ6K>> {
        if !repack_available() {
            return None;
        }
        self.q6_repack_cache.get_or_repack(weight, self.pool())
    }

    /// Bytes da cópia repackada Q6_K quando o peso é elegível ao layout 8×8.
    pub(crate) fn repacked_q6k_bytes(&self, weight: &Tensor) -> Option<usize> {
        if !repack_available() {
            return None;
        }
        self.q6_repack_cache.eligible_bytes(weight)
    }

    /// Indica se o peso Q6_K já está repackado no cache.
    pub(crate) fn repacked_q6k_cached(&self, weight: &Tensor) -> bool {
        self.q6_repack_cache.is_cached(weight)
    }

    /// Retorna o peso repackado no layout 8×8 adequado ao tipo do tensor.
    pub(crate) fn repacked_weight(&self, weight: &Tensor) -> Option<Arc<dyn RepackedWeight>> {
        match weight.dtype() {
            DType::Q4_K => self
                .repacked_q4k(weight)
                .map(|packed| packed as Arc<dyn RepackedWeight>),
            DType::Q6_K => self
                .repacked_q6k(weight)
                .map(|packed| packed as Arc<dyn RepackedWeight>),
            _ => None,
        }
    }

    /// Orçamento único compartilhado pelos repacks Q4_K, Q6_K e Q8_0.
    pub(crate) fn repack_budget(&self) -> &RepackBudget {
        &self.repack_budget
    }

    /// Estatísticas dos repacks em 8×8 e do orçamento de memória.
    #[must_use]
    pub fn repack_stats(&self) -> RepackStats {
        #[cfg(target_arch = "x86_64")]
        let weights = self.repack_cache.weights_count()
            + self.q6_repack_cache.weights_count()
            + self.q8_0_cache.weights_count();
        #[cfg(not(target_arch = "x86_64"))]
        let weights = self.repack_cache.weights_count() + self.q6_repack_cache.weights_count();
        let status = self
            .repack_budget
            .report()
            .map_or(RepackStatus::Pending, |report| report.status);
        RepackStats {
            weights,
            bytes: self.repack_budget.used(),
            limit: self.repack_budget.limit(),
            status,
        }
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
        Self::with_pool(1, None, RepackBudget::from_env())
    }
}

impl fmt::Debug for CpuBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuBackend")
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

/// Indica se o repack 8×8 (Q4_K/Q6_K) pode ser usado nesta CPU (AVX2+FMA em `x86_64`).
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

/// Indica se o `mat_vec` denso tem trabalho suficiente para o pool.
///
/// O limiar é menor que o de pesos quantizados porque o kernel denso SIMD é
/// mais rápido por operação e o despacho domina em matrizes pequenas.
#[cfg(target_arch = "x86_64")]
pub(crate) fn dense_parallel_worth(rows: usize, cols: usize) -> bool {
    rows >= 2 && rows.saturating_mul(cols) >= crate::dense_vec::DENSE_PARALLEL_MIN_WORK
}

/// Trabalho mínimo (cabeças × dimensão × posições) para paralelizar atenção.
///
/// Abaixo disso o custo de despacho do pool supera o ganho; com contexto
/// longo a atenção cresce linearmente e passa a valer a pena.
pub(crate) const ATTENTION_PARALLEL_MIN_WORK: usize = 100_000;

/// Indica se a atenção tem trabalho suficiente para o pool.
pub(crate) fn attention_parallel_worth(n_heads: usize, head_dim: usize, positions: usize) -> bool {
    n_heads.saturating_mul(head_dim).saturating_mul(positions) >= ATTENTION_PARALLEL_MIN_WORK
}
