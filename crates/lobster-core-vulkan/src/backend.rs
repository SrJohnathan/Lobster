//! Implementação de [`Backend`] sobre o dispositivo Vulkan.
//!
//! Cada método delega a validação e o despacho ao módulo de operações
//! correspondente; o contrato e as mensagens de erro seguem o backend CPU.

use lobster_core_backend::{Backend, BackendError, DeviceMemoryStats, DevicePlan, RopeParams};
use lobster_core_tensor::Tensor;

use crate::device::VulkanBackend;
use crate::{ops_attention, ops_elementwise, ops_embedding, ops_product, ops_rope};

impl Backend for VulkanBackend {
    fn mat_vec(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        ops_product::mat_vec(self, weight, input, output)
    }

    fn mat_mul(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        ops_product::mat_mul(self, weight, input, output)
    }

    fn mat_mul_transient(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        ops_product::mat_mul_transient(self, weight, input, output)
    }

    fn rms_norm(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        ops_elementwise::rms_norm(self, input, weight, epsilon, output)
    }

    fn rope(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError> {
        ops_rope::rope(self, input, params)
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
        ops_attention::attention(self, query, keys, values, seq_len, scale, output)
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        ops_elementwise::swiglu(self, gate, up, output)
    }

    fn add(&self, a: &Tensor, b: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        ops_elementwise::add(self, a, b, output)
    }

    fn add_bias_in_place(&self, input: &mut Tensor, bias: &Tensor) -> Result<(), BackendError> {
        ops_elementwise::add_bias_in_place(self, input, bias)
    }

    fn embedding(
        &self,
        table: &Tensor,
        token: usize,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        ops_embedding::embedding(self, table, token, output)
    }

    fn embedding_batch(
        &self,
        table: &Tensor,
        tokens: &[u32],
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        ops_embedding::embedding_batch(self, table, tokens, output)
    }

    fn rms_norm_batch(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        ops_elementwise::rms_norm_batch(self, input, weight, epsilon, output)
    }

    fn rope_batch(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError> {
        ops_rope::rope_batch(self, input, params)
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
        ops_attention::attention_batch(self, query, keys, values, start_position, scale, output)
    }

    fn begin_device_plan(&self) -> Result<Option<Box<dyn DevicePlan + '_>>, BackendError> {
        crate::plan::begin(self).map(Some)
    }

    fn preload_weights(&self, weights: &[&Tensor]) -> Result<(), BackendError> {
        let mut context = match self.state.lock() {
            Ok(context) => context,
            Err(poisoned) => poisoned.into_inner(),
        };
        context.preload_weights(weights)
    }

    fn device_memory_stats(&self) -> Option<DeviceMemoryStats> {
        Some(VulkanBackend::device_memory_stats(self))
    }

    fn reset_device_memory_peak(&self) {
        VulkanBackend::reset_device_memory_peak(self);
    }
}
