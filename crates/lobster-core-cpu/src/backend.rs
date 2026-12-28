//! Implementação do contrato [`Backend`] sobre o backend CPU.

use lobster_core_backend::{Backend, BackendError, RopeParams};
use lobster_core_tensor::Tensor;

use crate::batch;
#[cfg(target_arch = "x86_64")]
use crate::cpu::dense_parallel_worth;
use crate::cpu::{CpuBackend, attention_parallel_worth, parallel_worth};
use crate::ops;
use crate::ops_quant;
use crate::ops_quant_embed;
use crate::repack_budget::{RepackReport, RepackStatus};
use crate::validate::{
    expect_dense, expect_finite, expect_output_shape, expect_positive, expect_rank,
    expect_same_shape, expect_shape,
};

impl Backend for CpuBackend {
    fn mat_vec_group(
        &self,
        input: &Tensor,
        products: &mut [(&Tensor, &mut Tensor)],
    ) -> Result<(), BackendError> {
        #[cfg(target_arch = "x86_64")]
        if crate::projection_group::eligible(self, input, products)
            && products
                .iter()
                .any(|(w, _)| w.dtype() == lobster_core_tensor::DType::Q8_0)
            && let Some(blocks) = self.q8_0_blocks(input, 1, input.shape().dims()[0])
        {
            if products
                .iter()
                .all(|(w, _)| w.dtype() == lobster_core_tensor::DType::Q8_0)
            {
                return crate::q8_0_int::group(self, products, &blocks);
            }
            // Projeções mistas reutilizam o cache de ativação por chamada.
            for (weight, output) in products {
                self.mat_vec(weight, input, output)?;
            }
            return Ok(());
        }
        if crate::projection_group::eligible(self, input, products) {
            return crate::projection_group::execute(self, input, products);
        }
        for (weight, output) in products {
            self.mat_vec(weight, input, output)?;
        }
        Ok(())
    }

    fn mat_vec_many(
        &self,
        products: &mut [(&Tensor, &Tensor, &mut Tensor)],
    ) -> Result<(), BackendError> {
        if crate::projection_group::eligible_many(self, products) {
            return crate::projection_group::execute_many(self, products);
        }
        for (weight, input, output) in products {
            self.mat_vec(weight, input, output)?;
        }
        Ok(())
    }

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
            #[cfg(target_arch = "x86_64")]
            if weight.dtype() == lobster_core_tensor::DType::Q8_0
                && let Some(blocks) = self.q8_0_blocks(input, 1, cols)
            {
                let pool = self.pool().filter(|_| parallel_worth(rows, cols));
                return crate::q8_0_int::product(
                    weight,
                    &blocks,
                    1,
                    output,
                    pool,
                    self.q8_0_packed(weight).as_deref(),
                );
            }
            let q8 = self.q8_blocks(input, weight.dtype(), 1, cols, false);
            let q8_slice = q8.as_deref().map(Vec::as_slice);
            // No decode, só o Q4_K repackado compensa: o bloco Q6_K 8×8
            // expandido tem ~30% mais bytes e perde para o kernel bruto
            // limitado por banda. O Q6_K repackado fica para o prefill.
            let packed = if q8_slice.is_some() {
                self.repacked_q4k(weight)
            } else {
                None
            };
            let packed_ref = packed.as_deref();
            if let Some(pool) = self.pool() {
                if parallel_worth(rows, cols) {
                    return ops_quant::mat_vec_parallel(
                        weight, input, output, pool, q8_slice, packed_ref,
                    );
                }
            }
            return ops_quant::mat_vec(weight, input, output, q8_slice, packed_ref);
        }
        expect_dense(weight, OP)?;
        // Caminho denso AVX2/FMA (F32 ou F16): em série ou distribuído por
        // linhas no pool quando o trabalho compensa o despacho.
        #[cfg(target_arch = "x86_64")]
        {
            if dense_parallel_worth(rows, cols)
                && let Some(pool) = self.pool()
                && crate::dense_vec::mat_vec_parallel(weight, input, output, pool)
            {
                return Ok(());
            }
            if crate::dense_vec::mat_vec(weight, input, output) {
                return Ok(());
            }
        }
        if let Some(pool) = self.pool() {
            if parallel_worth(rows, cols) {
                ops::mat_vec_parallel(weight, input, output, pool);
                return Ok(());
            }
        }
        ops::mat_vec(weight, input, output);
        Ok(())
    }

    fn mat_mul(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        batch::mat_mul(self, weight, input, output)
    }

    fn mat_mul_id(
        &self,
        weights: &[Tensor],
        input: &Tensor,
        row_map: &[usize],
        ids: &[usize],
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        if self.pool().is_some() {
            if crate::ops_quant_mat_mul_id::eligible(weights, input, output) {
                return crate::ops_quant_mat_mul_id::mat_mul_id(
                    self, weights, input, row_map, ids, output,
                );
            }
            if crate::ops_quant_mat_mul_id_q8_0::eligible(weights, input, output)
                && crate::ops_quant_mat_mul_id_q8_0::mat_mul_id(
                    self, weights, input, row_map, ids, output,
                )?
            {
                return Ok(());
            }
        }
        lobster_core_backend::mat_mul_id_fallback(self, weights, input, row_map, ids, output)
    }

    fn mat_mul_group(
        &self,
        input: &Tensor,
        products: &mut [(&Tensor, &mut Tensor)],
    ) -> Result<(), BackendError> {
        if self.pool().is_some()
            && crate::ops_quant_mat_mul_group::eligible(input, products)
            && crate::ops_quant_mat_mul_group::mat_mul_group(self, input, products)?
        {
            return Ok(());
        }
        for (weight, output) in products {
            self.mat_mul(weight, input, output)?;
        }
        Ok(())
    }

    fn embedding_batch(
        &self,
        table: &Tensor,
        tokens: &[u32],
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        batch::embedding_batch(table, tokens, output)
    }

    fn rms_norm_batch(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        batch::rms_norm_batch(input, weight, epsilon, output)
    }

    fn rope_batch(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError> {
        batch::rope_batch(input, params)
    }

    fn attention_batch(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        start_position: usize,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        batch::attention_batch(
            self,
            "attention_batch",
            query,
            keys,
            values,
            start_position,
            None,
            scale,
            output,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_batch_windowed(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        start_position: usize,
        window: Option<usize>,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        batch::attention_batch(
            self,
            "attention_batch_windowed",
            query,
            keys,
            values,
            start_position,
            window,
            scale,
            output,
        )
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
        run_attention(
            self,
            "attention",
            query,
            keys,
            values,
            seq_len,
            None,
            scale,
            output,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_windowed(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        seq_len: usize,
        window: Option<usize>,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        run_attention(
            self,
            "attention_windowed",
            query,
            keys,
            values,
            seq_len,
            window,
            scale,
            output,
        )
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

    fn add_bias_in_place(&self, input: &mut Tensor, bias: &Tensor) -> Result<(), BackendError> {
        const OP: &str = "add_bias_in_place";
        let rank = input.shape().rank();
        if rank != 1 && rank != 2 {
            return Err(BackendError::InvalidRank {
                op: OP,
                expected: "1 ([linhas]) ou 2 ([lote, linhas])",
                actual: rank,
            });
        }
        expect_rank(bias, OP, 1, "1 ([linhas])")?;
        let dims = input.shape().dims();
        let rows = dims[rank - 1];
        if rows == 0 {
            return Err(BackendError::InvalidParameter {
                op: OP,
                name: "linhas",
            });
        }
        expect_shape(bias, OP, &[rows])?;
        expect_dense(input, OP)?;
        expect_dense(bias, OP)?;
        ops::add_bias_in_place(input, bias);
        Ok(())
    }

    fn preload_linear_weights(&self, weights: &[&Tensor]) -> Result<(), BackendError> {
        let budget = self.repack_budget();
        let mut eligible = 0usize;
        let mut missing = 0usize;
        for weight in weights {
            if let Some(bytes) = self.repacked_q4k_bytes(weight) {
                eligible = eligible.saturating_add(bytes);
                if !self.repacked_q4k_cached(weight) {
                    missing = missing.saturating_add(bytes);
                }
            }
            if let Some(bytes) = self.repacked_q6k_bytes(weight) {
                eligible = eligible.saturating_add(bytes);
                if !self.repacked_q6k_cached(weight) {
                    missing = missing.saturating_add(bytes);
                }
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(bytes) = self.q8_0_repack_bytes(weight) {
                eligible = eligible.saturating_add(bytes);
                if !self.q8_0_repack_cached(weight) {
                    missing = missing.saturating_add(bytes);
                }
            }
        }
        let limit = budget.limit();
        let status = if limit == 0 || budget.is_denied() {
            RepackStatus::Disabled
        } else if eligible == 0 {
            RepackStatus::NothingEligible
        } else if missing > budget.available() {
            RepackStatus::OverBudget
        } else {
            RepackStatus::Enabled
        };
        if status == RepackStatus::Enabled {
            for weight in weights {
                // O repack é opcional: formas inelegíveis seguem no caminho
                // original sem erro.
                let _ = self.repacked_q4k(weight);
                let _ = self.repacked_q6k(weight);
                #[cfg(target_arch = "x86_64")]
                let _ = self.q8_0_packed(weight);
            }
            // Fecha o conjunto de repacks na carga: pesos fora da lista (ex.:
            // pilhas de especialistas do MoE) seguem no kernel bruto, sem
            // cópia tardia nem crescimento de RAM durante a inferência.
            budget.deny();
        } else if matches!(status, RepackStatus::Disabled | RepackStatus::OverBudget) {
            // Decisão tudo-ou-nada: bloqueia repacks tardios para não encher a
            // RAM pela metade.
            budget.deny();
        }
        let report = RepackReport {
            status,
            eligible_bytes: eligible,
            used_bytes: budget.used(),
        };
        budget.set_report(report);
        // A biblioteca é silenciosa por padrão; o registro só sai no stderr
        // quando o usuário pede com LOBSTER_REPACK_LOG=1.
        if std::env::var_os("LOBSTER_REPACK_LOG").as_deref() == Some(std::ffi::OsStr::new("1")) {
            eprintln!(
                "repack: estado={} bytes_usados={} bytes_elegiveis={} limite={} motivo={}",
                status.as_str(),
                report.used_bytes,
                report.eligible_bytes,
                limit,
                status.reason()
            );
        }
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

// Valida e executa a atenção de query única (com ou sem janela).
#[allow(clippy::too_many_arguments)]
fn run_attention(
    cpu: &CpuBackend,
    op: &'static str,
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    seq_len: usize,
    window: Option<usize>,
    scale: f32,
    output: &mut Tensor,
) -> Result<(), BackendError> {
    expect_rank(query, op, 2, "2 ([n_heads, head_dim])")?;
    expect_rank(keys, op, 3, "3 ([n_kv, capacity, head_dim])")?;
    expect_rank(values, op, 3, "3 ([n_kv, capacity, head_dim])")?;
    expect_rank(output, op, 2, "2 ([n_heads, head_dim])")?;

    let q_dims = query.shape().dims();
    let (n_heads, head_dim) = (q_dims[0], q_dims[1]);
    if n_heads == 0 || head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op,
            name: "n_heads/head_dim",
        });
    }
    let kv_dims = keys.shape().dims();
    let (n_kv, capacity) = (kv_dims[0], kv_dims[1]);
    if n_kv == 0 || capacity == 0 {
        return Err(BackendError::InvalidParameter { op, name: "keys" });
    }
    expect_shape(values, op, kv_dims)?;
    if n_heads % n_kv != 0 {
        return Err(BackendError::ShapeMismatch {
            op,
            detail: format!("n_heads ({n_heads}) precisa ser múltiplo de n_kv ({n_kv})"),
        });
    }
    expect_output_shape(output, op, q_dims)?;
    if seq_len == 0 || seq_len > capacity {
        return Err(BackendError::InvalidParameter {
            op,
            name: "seq_len",
        });
    }
    if window == Some(0) {
        return Err(BackendError::InvalidParameter { op, name: "window" });
    }
    expect_finite(op, "scale", scale)?;
    expect_dense(query, op)?;
    expect_dense(keys, op)?;
    expect_dense(values, op)?;
    expect_dense(output, op)?;
    let positions = window.map_or(seq_len, |limit| limit.min(seq_len));
    let pool = cpu
        .pool()
        .filter(|_| attention_parallel_worth(n_heads, head_dim, positions));
    ops::attention(query, keys, values, seq_len, window, scale, output, pool);
    Ok(())
}
