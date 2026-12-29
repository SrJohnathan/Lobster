//! Implementação de [`DevicePlan`] delegando às operações do plano Vulkan.

use lobster_core_backend::{BackendError, DevicePlan, DeviceTensorId, RopeParams};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::plan::{
    VulkanPlan, attention, elementwise, epilogue, group, kv, product, record, rope, tensor,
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
}
