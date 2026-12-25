//! Pré-carga de pesos no cache WGPU.

use std::collections::HashSet;

use lobster_core_backend::BackendError;
use lobster_core_tensor::Tensor;
use wgpu::PollType;

use crate::device::Context;

impl Context {
    /// Envia em lote os pesos que ainda não estão no cache persistente.
    ///
    /// Duplicatas por `content_id` são processadas uma única vez. O
    /// `write_buffer` de cada peso é seguido de um `poll` no final para que a
    /// transferência seja concluída durante a carga do modelo.
    pub(crate) fn preload_weights(&mut self, weights: &[&Tensor]) -> Result<(), BackendError> {
        const OP: &str = "preload_weights";
        self.weight_cache.start_operation();
        let mut seen = HashSet::new();
        let mut uploaded = false;
        for &tensor in weights {
            if !seen.insert(tensor.content_id()) {
                continue;
            }
            self.resolve_weight(OP, tensor)?;
            uploaded = true;
        }
        if uploaded {
            self.device
                .poll(PollType::wait_indefinitely())
                .map_err(|err| BackendError::ExecutionFailed {
                    op: OP,
                    detail: format!("poll: {err}"),
                })?;
        }
        Ok(())
    }
}
