//! Implementação de [`DevicePlan`] delegando às operações do plano Vulkan.

use lobster_core_backend::{BackendError, DevicePlan, DeviceTensorId, RopeParams};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::plan::{
    VulkanPlan, argmax, attention, delta, elementwise, epilogue, group, hc, kv, product, qsa,
    record, rope, tensor,
};

impl DevicePlan for VulkanPlan<'_> {
    fn alloc(&mut self, shape: Shape, dtype: DType) -> Result<DeviceTensorId, BackendError> {
        tensor::alloc(self, shape, dtype)
    }

    fn reshape(&mut self, tensor_id: DeviceTensorId, shape: Shape) -> Result<(), BackendError> {
        tensor::reshape(self, tensor_id, shape)
    }

    fn tensor_shape(&self, tensor_id: DeviceTensorId) -> Result<Shape, BackendError> {
        Ok(self.tensor(tensor_id, "tensor_shape")?.shape.clone())
    }

    fn upload(&mut self, tensor_id: DeviceTensorId, source: &Tensor) -> Result<(), BackendError> {
        tensor::upload(self, tensor_id, source)
    }

    fn upload_region_bytes(
        &mut self,
        tensor_id: DeviceTensorId,
        byte_offset: u64,
        bytes: &[u8],
    ) -> Result<(), BackendError> {
        tensor::upload_region_bytes(self, tensor_id, byte_offset, bytes)
    }

    fn attach_kv_cache(
        &mut self,
        cache_id: u64,
        layer: usize,
        keys: &Tensor,
        values: &Tensor,
        valid_positions: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), BackendError> {
        kv::attach_kv_cache(self, cache_id, layer, keys, values, valid_positions)
    }

    fn attach_kv_cache_q4_0(
        &mut self,
        cache_id: u64,
        layer: usize,
        keys: &Tensor,
        values: &Tensor,
        valid_positions: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), BackendError> {
        kv::attach_kv_cache_q4_0(self, cache_id, layer, keys, values, valid_positions)
    }

    fn embedding(
        &mut self,
        table: &Tensor,
        token: usize,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        product::embedding(self, table, token, output)
    }

    fn embedding_batch(
        &mut self,
        table: &Tensor,
        tokens: &[u32],
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        product::embedding_batch(self, table, tokens, output)
    }

    fn mat_vec(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        product::mat_vec(self, weight, input, output)
    }

    fn mat_vec_dense_exact(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        product::mat_vec_dense_exact(self, weight, input, output)
    }

    fn mat_mul(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        product::mat_mul(self, weight, input, output)
    }

    fn mat_vec_group(
        &mut self,
        input: DeviceTensorId,
        products: &mut [(&Tensor, DeviceTensorId)],
    ) -> Result<(), BackendError> {
        group::mat_vec_group(self, input, products)
    }

    fn mat_mul_group(
        &mut self,
        input: DeviceTensorId,
        products: &mut [(&Tensor, DeviceTensorId)],
    ) -> Result<(), BackendError> {
        group::mat_mul_group(self, input, products)
    }

    fn mat_vec_add(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        residual: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        epilogue::mat_vec_add(self, weight, input, residual, output)
    }

    fn mat_mul_add(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        residual: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        epilogue::mat_mul_add(self, weight, input, residual, output)
    }

    fn mat_vec_swiglu(
        &mut self,
        gate_weight: &Tensor,
        up_weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        epilogue::mat_vec_swiglu(self, gate_weight, up_weight, input, output)
    }

    fn mat_mul_swiglu(
        &mut self,
        gate_weight: &Tensor,
        up_weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        epilogue::mat_mul_swiglu(self, gate_weight, up_weight, input, output)
    }

    fn rms_norm(
        &mut self,
        input: DeviceTensorId,
        weight: &Tensor,
        epsilon: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        elementwise::rms_norm(self, input, weight, epsilon, output)
    }

    fn rms_norm_batch(
        &mut self,
        input: DeviceTensorId,
        weight: &Tensor,
        epsilon: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        elementwise::rms_norm_batch(self, input, weight, epsilon, output)
    }

    fn rope(&mut self, input: DeviceTensorId, params: RopeParams) -> Result<(), BackendError> {
        rope::rope(self, input, params)
    }

    fn rope_batch(
        &mut self,
        input: DeviceTensorId,
        params: RopeParams,
    ) -> Result<(), BackendError> {
        rope::rope_batch(self, input, params)
    }

    fn rope_pair(
        &mut self,
        a: DeviceTensorId,
        params_a: RopeParams,
        b: DeviceTensorId,
        params_b: RopeParams,
    ) -> Result<(), BackendError> {
        rope::rope_pair(self, a, params_a, b, params_b)
    }

    fn swiglu(
        &mut self,
        gate: DeviceTensorId,
        up: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        elementwise::swiglu(self, gate, up, output)
    }

    fn gelu_mul(
        &mut self,
        gate: DeviceTensorId,
        up: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        elementwise::gelu_mul(self, gate, up, output)
    }

    fn scale(
        &mut self,
        input: DeviceTensorId,
        scalar: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        elementwise::scale(self, input, scalar, output)
    }

    fn add_scaled(
        &mut self,
        a: DeviceTensorId,
        b: DeviceTensorId,
        scalar: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        elementwise::add_scaled(self, a, b, scalar, output)
    }

    fn rope_table(
        &mut self,
        input: DeviceTensorId,
        table: DeviceTensorId,
    ) -> Result<(), BackendError> {
        rope::rope_table(self, input, table)
    }

    fn add(
        &mut self,
        a: DeviceTensorId,
        b: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        elementwise::add(self, a, b, output)
    }

    fn add_bias_in_place(
        &mut self,
        input: DeviceTensorId,
        bias: &Tensor,
    ) -> Result<(), BackendError> {
        elementwise::add_bias_in_place(self, input, bias)
    }

    fn append_kv(
        &mut self,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        k: DeviceTensorId,
        v: DeviceTensorId,
        position: usize,
        count: usize,
    ) -> Result<(), BackendError> {
        attention::append_kv(self, keys, values, k, v, position, count)
    }

    fn attention(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        seq_len: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        attention::attention(self, query, keys, values, seq_len, scale, output)
    }

    fn attention_batch(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        start_position: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        attention::attention_batch(self, query, keys, values, start_position, scale, output)
    }

    fn attention_windowed(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        seq_len: usize,
        window: Option<usize>,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        attention::attention_windowed(self, query, keys, values, seq_len, window, scale, output)
    }

    fn attention_batch_windowed(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        start_position: usize,
        window: Option<usize>,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        attention::attention_batch_windowed(
            self,
            query,
            keys,
            values,
            start_position,
            window,
            scale,
            output,
        )
    }

    fn copy_region(
        &mut self,
        source: DeviceTensorId,
        source_offset_bytes: usize,
        target: DeviceTensorId,
        target_offset_bytes: usize,
        size_bytes: usize,
    ) -> Result<(), BackendError> {
        tensor::copy_region(
            self,
            source,
            source_offset_bytes,
            target,
            target_offset_bytes,
            size_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_rows(
        &mut self,
        source: DeviceTensorId,
        source_offset_bytes: usize,
        source_stride_bytes: usize,
        target: DeviceTensorId,
        target_offset_bytes: usize,
        row_bytes: usize,
        rows: usize,
    ) -> Result<(), BackendError> {
        tensor::copy_rows(
            self,
            source,
            source_offset_bytes,
            source_stride_bytes,
            target,
            target_offset_bytes,
            row_bytes,
            rows,
        )
    }

    fn argmax_rows(
        &mut self,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        argmax::argmax_rows(self, input, output)
    }

    fn request_readback(&mut self, tensor_id: DeviceTensorId) -> Result<(), BackendError> {
        tensor::request_readback(self, tensor_id)
    }

    fn commit(&mut self) -> Result<(), BackendError> {
        record::commit(self)
    }

    fn read_output(
        &mut self,
        tensor_id: DeviceTensorId,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        tensor::read_output(self, tensor_id, output)
    }

    fn rms_norm_grouped(
        &mut self,
        input: DeviceTensorId,
        weight: &Tensor,
        group_size: usize,
        epsilon: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        hc::rms_norm_grouped(self, input, weight, group_size, epsilon, output)
    }

    fn hc_sigmoid_mix(
        &mut self,
        xn: DeviceTensorId,
        gate: DeviceTensorId,
        streams: usize,
        width: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        hc::hc_sigmoid_mix(self, xn, gate, streams, width, scale, output)
    }

    fn hc_sigmoid_mix_batch(
        &mut self,
        xn: DeviceTensorId,
        gate: DeviceTensorId,
        batch: usize,
        streams: usize,
        width: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        hc::hc_sigmoid_mix_batch(self, xn, gate, batch, streams, width, scale, output)
    }

    fn hc_combine(
        &mut self,
        residual: DeviceTensorId,
        block: DeviceTensorId,
        inject: DeviceTensorId,
        width: usize,
    ) -> Result<(), BackendError> {
        hc::hc_combine(self, residual, block, inject, width)
    }

    fn hc_combine_batch(
        &mut self,
        residual: DeviceTensorId,
        block: DeviceTensorId,
        inject: DeviceTensorId,
        batch: usize,
        width: usize,
    ) -> Result<(), BackendError> {
        hc::hc_combine_batch(self, residual, block, inject, batch, width)
    }

    fn silu_scaled(
        &mut self,
        input: DeviceTensorId,
        scalar: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        hc::silu_scaled(self, input, scalar, output)
    }

    fn delta_conv_silu(
        &mut self,
        input: DeviceTensorId,
        weight: &Tensor,
        history: DeviceTensorId,
        channels: usize,
        kernel: usize,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        delta::delta_conv_silu(self, input, weight, history, channels, kernel, output)
    }

    fn l2_norm_heads(
        &mut self,
        input: DeviceTensorId,
        heads: usize,
        head_dim: usize,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        delta::l2_norm_heads(self, input, heads, head_dim, epsilon)
    }

    fn delta_gates(
        &mut self,
        raw: DeviceTensorId,
        dt: &Tensor,
        ssm_a: &Tensor,
        beta: DeviceTensorId,
        gate: DeviceTensorId,
    ) -> Result<(), BackendError> {
        delta::delta_gates(self, raw, dt, ssm_a, beta, gate)
    }

    fn delta_recurrence(
        &mut self,
        state: DeviceTensorId,
        q: DeviceTensorId,
        k: DeviceTensorId,
        v: DeviceTensorId,
        gate: DeviceTensorId,
        beta: DeviceTensorId,
        n_k_heads: usize,
        head_dim: usize,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        delta::delta_recurrence(
            self, state, q, k, v, gate, beta, n_k_heads, head_dim, output,
        )
    }

    fn gated_norm_heads(
        &mut self,
        input: DeviceTensorId,
        z: DeviceTensorId,
        weight: &Tensor,
        head_dim: usize,
        epsilon: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        delta::gated_norm_heads(self, input, z, weight, head_dim, epsilon, output)
    }

    fn attach_delta_state(
        &mut self,
        cache_id: u64,
        layer: usize,
        history: &[f32],
        state: &[f32],
        upload: bool,
    ) -> Result<(DeviceTensorId, DeviceTensorId), BackendError> {
        delta::attach_delta_state(self, cache_id, layer, history, state, upload)
    }

    fn rms_norm_heads(
        &mut self,
        input: DeviceTensorId,
        weight: &Tensor,
        head_dim: usize,
        epsilon: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        qsa::rms_norm_heads(self, input, weight, head_dim, epsilon, output)
    }

    fn rope_table_partial(
        &mut self,
        input: DeviceTensorId,
        table: DeviceTensorId,
        rope_dim: usize,
    ) -> Result<(), BackendError> {
        qsa::rope_table_partial(self, input, table, rope_dim)
    }

    fn kv_write_q4_0(
        &mut self,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        k: DeviceTensorId,
        v: DeviceTensorId,
        n_kv: usize,
        head_dim: usize,
        capacity: usize,
        position: usize,
    ) -> Result<(), BackendError> {
        qsa::kv_write_q4_0(self, keys, values, k, v, n_kv, head_dim, capacity, position)
    }

    fn sigmoid_mul(
        &mut self,
        input: DeviceTensorId,
        gate: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        qsa::sigmoid_mul(self, input, gate, output)
    }

    fn indexer_score(
        &mut self,
        query: DeviceTensorId,
        pooled: DeviceTensorId,
        n_heads: usize,
        dim: usize,
        blocks: usize,
        scale: f32,
        scores: DeviceTensorId,
    ) -> Result<(), BackendError> {
        qsa::indexer_score(self, query, pooled, n_heads, dim, blocks, scale, scores)
    }

    fn indexer_pool(
        &mut self,
        raw: DeviceTensorId,
        weight: &Tensor,
        table: DeviceTensorId,
        pooled: DeviceTensorId,
        dim: usize,
        kpool: usize,
        first: usize,
        block: usize,
        rope_dim: usize,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        qsa::indexer_pool(
            self, raw, weight, table, pooled, dim, kpool, first, block, rope_dim, epsilon,
        )
    }

    fn attention_selected_q4_0(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        cells: DeviceTensorId,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        capacity: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        qsa::attention_selected_q4_0(
            self, query, keys, values, cells, n_heads, n_kv, head_dim, capacity, scale, output,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_prefix_q4_0(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        n_cells: usize,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        capacity: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        qsa::attention_prefix_q4_0(
            self, query, keys, values, n_cells, n_heads, n_kv, head_dim, capacity, scale, output,
        )
    }

    fn attach_qsa_state(
        &mut self,
        cache_id: u64,
        layer: usize,
        keys: &Tensor,
        values: &Tensor,
        raw: &[f32],
        pooled: &[f32],
        index_dim: usize,
        kpool: usize,
        valid_positions: usize,
        upload: bool,
    ) -> Result<
        (
            DeviceTensorId,
            DeviceTensorId,
            DeviceTensorId,
            DeviceTensorId,
        ),
        BackendError,
    > {
        qsa::attach_qsa_state(
            self,
            cache_id,
            layer,
            keys,
            values,
            raw,
            pooled,
            index_dim,
            kpool,
            valid_positions,
            upload,
        )
    }
}
