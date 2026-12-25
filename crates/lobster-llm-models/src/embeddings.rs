//! Prefill a partir de embeddings externos, incluindo os de mídia.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::{
    KvCache, LlamaModel, ModelError, batch_workspace::BatchWorkspace, prefill::PREFILL_CHUNK,
};

impl LlamaModel {
    /// Processa embeddings F32 `[tokens, n_embd]` na posição atual do cache.
    ///
    /// Permite intercalar texto e mídia com chamadas a [`Self::forward`].
    /// Escreve os logits do último embedding.
    ///
    /// # Errors
    ///
    /// Retorna erro para forma, tipo, cache ou capacidade incompatíveis.
    pub fn forward_embeddings(
        &self,
        backend: &dyn Backend,
        embeddings: &Tensor,
        cache: &mut KvCache,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        let dims = embeddings.shape().dims();
        if dims.len() != 2 || dims[0] == 0 || dims[1] != self.config.n_embd {
            return Err(ModelError::InvalidConfig(
                "embeddings exigem forma [tokens, n_embd]",
            ));
        }
        let values = embeddings
            .as_f32()
            .ok_or(ModelError::InvalidConfig("embeddings devem ser F32"))?;
        if !cache.matches(&self.config) {
            return Err(ModelError::CacheMismatch);
        }
        if logits.shape().dims() != [self.config.n_vocab] {
            return Err(ModelError::InvalidConfig("forma de logits inválida"));
        }
        if cache
            .len()
            .checked_add(dims[0])
            .is_none_or(|end| end > cache.capacity())
        {
            return Err(ModelError::ContextLengthExceeded {
                capacity: cache.capacity(),
            });
        }
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let row_width = self.config.n_embd;
        for chunk in values.chunks(PREFILL_CHUNK * row_width) {
            let count = chunk.len() / row_width;
            let mut ws = BatchWorkspace::new(&self.config, count)?;
            ws.x = Tensor::from_f32(Shape::new(vec![count, row_width]), chunk.to_vec())?;
            self.forward_batch_workspace(backend, ws, cache, output, logits)?;
        }
        Ok(())
    }
}
