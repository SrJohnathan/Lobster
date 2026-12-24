//! Implementação escalar de referência do contrato [`Backend`].

use lobster_core_backend::{Backend, BackendError};
use lobster_core_tensor::Tensor;

use crate::ops;
use crate::validate::{
    expect_finite, expect_output_shape, expect_positive, expect_rank, expect_same_shape,
    expect_shape,
};

/// Backend CPU escalar, sem SIMD nem threads.
///
/// Serve como referência funcional e numérica para os kernels otimizados das
/// próximas fases. Não mantém estado interno e pode ser compartilhado.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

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
        ops::rms_norm(input, weight, epsilon, output);
        Ok(())
    }

    fn rope(
        &self,
        input: &mut Tensor,
        position: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        freq_base: f32,
    ) -> Result<(), BackendError> {
        const OP: &str = "rope";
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
        ops::rope(input, position, n_heads, head_dim, rope_dim, freq_base);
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
        ops::attention(query, keys, values, seq_len, scale, output);
        Ok(())
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        const OP: &str = "swiglu";
        expect_same_shape(gate, up, OP)?;
        expect_same_shape(gate, output, OP)?;
        ops::swiglu(gate, up, output);
        Ok(())
    }

    fn add(&self, a: &Tensor, b: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        const OP: &str = "add";
        expect_same_shape(a, b, OP)?;
        expect_same_shape(a, output, OP)?;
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
        ops::embedding(table, token, output);
        Ok(())
    }
}
