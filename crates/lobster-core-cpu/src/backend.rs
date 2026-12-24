//! Implementação escalar de referência do contrato [`Backend`].

use std::fmt;
use std::sync::Arc;

use lobster_core_backend::{Backend, BackendError, RopeParams};
use lobster_core_tensor::Tensor;
use rayon::ThreadPool;

use crate::ops;
use crate::ops_quant;
use crate::ops_quant_embed;
use crate::validate::{
    expect_dense, expect_finite, expect_output_shape, expect_positive, expect_rank,
    expect_same_shape, expect_shape,
};

/// Trabalho mínimo (`linhas * colunas`) para acionar o caminho paralelo.
///
/// Medido em `i5-13400F`: matrizes pequenas (ex.: 256×2048 ≈ 0,5M de pesos)
/// gastam mais com a sincronização do pool (~70 µs) do que ganham; a partir de
/// ~4M de pesos o ganho já compensa e em 5632×2048 o paralelo é ~2× mais rápido.
const PARALLEL_MIN_WORK: usize = 3_000_000;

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
fn parallel_worth(rows: usize, cols: usize) -> bool {
    rows >= 2 && rows.saturating_mul(cols) >= PARALLEL_MIN_WORK
}

impl Backend for CpuBackend {
    fn mat_vec(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        const OP: &str = "mat_vec";
        expect_rank(weight, OP, 2, "2 ([linhas, colunas])")?;
        expect_rank(input, OP, 1, "1 ([colunas])")?;
        expect_rank(output, OP, 1, "1 ([linhas])")?;
        let dims = weight.shape().dims();
        let (rows, cols) = (dims[0], dims[1]);
        expect_shape(input, OP, &[cols])?;
        expect_output_shape(output, OP, &[rows])?;
        expect_dense(input, OP)?;
        expect_dense(output, OP)?;
        if weight.dtype().is_quantized() {
            if let Some(pool) = &self.pool {
                if parallel_worth(rows, cols) {
                    return ops_quant::mat_vec_parallel(weight, input, output, pool);
                }
            }
            return ops_quant::mat_vec(weight, input, output);
        }
        expect_dense(weight, OP)?;
        if let Some(pool) = &self.pool {
            if parallel_worth(rows, cols) {
                ops::mat_vec_parallel(weight, input, output, pool);
                return Ok(());
            }
        }
        ops::mat_vec(weight, input, output);
        Ok(())
    }

    fn rms_norm(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        const OP: &str = "rms_norm";
        expect_rank(input, OP, 1, "1 ([n])")?;
        expect_rank(weight, OP, 1, "1 ([n])")?;
        expect_rank(output, OP, 1, "1 ([n])")?;
        let dims = input.shape().dims();
        if dims[0] == 0 {
            return Err(BackendError::InvalidParameter { op: OP, name: "n" });
        }
        expect_shape(weight, OP, dims)?;
        expect_output_shape(output, OP, dims)?;
        expect_positive(OP, "epsilon", epsilon)?;
        expect_dense(input, OP)?;
        expect_dense(weight, OP)?;
        expect_dense(output, OP)?;
        ops::rms_norm(input, weight, epsilon, output);
        Ok(())
    }

    fn rope(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError> {
        const OP: &str = "rope";
        let RopeParams {
            n_heads,
            head_dim,
            rope_dim,
            freq_base,
            ..
        } = params;
        expect_rank(input, OP, 2, "2 ([n_heads, head_dim])")?;
        if n_heads == 0 || head_dim == 0 {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "n_heads/head_dim",
            });
        }
        expect_shape(input, OP, &[n_heads, head_dim])?;
        if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "rope_dim",
            });
        }
        expect_positive(OP, "freq_base", freq_base)?;
        expect_dense(input, OP)?;
        ops::rope(input, params);
        Ok(())
    }

    fn attention(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        seq_len: usize,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        const OP: &str = "attention";
        expect_rank(query, OP, 2, "2 ([n_heads, head_dim])")?;
        expect_rank(keys, OP, 3, "3 ([n_kv, capacity, head_dim])")?;
        expect_rank(values, OP, 3, "3 ([n_kv, capacity, head_dim])")?;
        expect_rank(output, OP, 2, "2 ([n_heads, head_dim])")?;

        let q_dims = query.shape().dims();
        let (n_heads, head_dim) = (q_dims[0], q_dims[1]);
        if n_heads == 0 || head_dim == 0 {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "n_heads/head_dim",
            });
        }
        let kv_dims = keys.shape().dims();
        let (n_kv, capacity) = (kv_dims[0], kv_dims[1]);
        if n_kv == 0 || capacity == 0 {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "keys",
            });
        }
        expect_shape(values, OP, kv_dims)?;
        if n_heads % n_kv != 0 {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: format!("n_heads ({n_heads}) precisa ser múltiplo de n_kv ({n_kv})"),
            });
        }
        expect_output_shape(output, OP, q_dims)?;
        if seq_len == 0 || seq_len > capacity {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "seq_len",
            });
        }
        expect_finite(OP, "scale", scale)?;
        expect_dense(query, OP)?;
        expect_dense(keys, OP)?;
        expect_dense(values, OP)?;
        expect_dense(output, OP)?;
        ops::attention(query, keys, values, seq_len, scale, output);
        Ok(())
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        const OP: &str = "swiglu";
        expect_same_shape(gate, up, OP)?;
        expect_same_shape(gate, output, OP)?;
        expect_dense(gate, OP)?;
        expect_dense(up, OP)?;
        expect_dense(output, OP)?;
        ops::swiglu(gate, up, output);
        Ok(())
    }

    fn add(&self, a: &Tensor, b: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        const OP: &str = "add";
        expect_same_shape(a, b, OP)?;
        expect_same_shape(a, output, OP)?;
        expect_dense(a, OP)?;
        expect_dense(b, OP)?;
        expect_dense(output, OP)?;
        ops::add(a, b, output);
        Ok(())
    }

    fn embedding(
        &self,
        table: &Tensor,
        token: usize,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        const OP: &str = "embedding";
        expect_rank(table, OP, 2, "2 ([vocab, embedding_dim])")?;
        expect_rank(output, OP, 1, "1 ([embedding_dim])")?;
        let dims = table.shape().dims();
        let (vocab, embedding_dim) = (dims[0], dims[1]);
        if embedding_dim == 0 {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "embedding_dim",
            });
        }
        expect_shape(output, OP, &[embedding_dim])?;
        if token >= vocab {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "token",
            });
        }
        expect_dense(output, OP)?;
        if table.dtype().is_quantized() {
            return ops_quant_embed::embedding(table, token, output);
        }
        expect_dense(table, OP)?;
        ops::embedding(table, token, output);
        Ok(())
    }
}
