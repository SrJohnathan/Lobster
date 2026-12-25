//! Seleção da arquitetura sem acoplar o runtime aos kernels de cada modelo.

use lobster_core_backend::Backend;
use lobster_core_tensor::Tensor;
use lobster_llm_gguf::GgufFile;
use lobster_llm_models::{Gemma4Cache, Gemma4Model, KvCache, LlamaConfig, LlamaModel, ModelError};

pub(crate) enum Model {
    Llama(Box<LlamaModel>),
    Gemma4(Box<Gemma4Model>),
}

pub(crate) enum Cache {
    Llama(Box<KvCache>),
    Gemma4(Box<Gemma4Cache>),
}

impl Model {
    // A arquitetura declarada no GGUF determina o carregador.
    pub(crate) fn load(gguf: &GgufFile) -> Result<Self, ModelError> {
        if gguf.metadata().get_str("general.architecture") == Some("gemma4") {
            Ok(Self::Gemma4(Box::new(Gemma4Model::from_gguf(gguf)?)))
        } else {
            Ok(Self::Llama(Box::new(LlamaModel::from_gguf(gguf)?)))
        }
    }

    pub(crate) fn config(&self) -> &LlamaConfig {
        match self {
            Self::Llama(model) => model.config(),
            Self::Gemma4(model) => model.config().summary(),
        }
    }

    // Ambos os caminhos pré-carregam os pesos lineares no backend escolhido.
    pub(crate) fn preload(&self, backend: &dyn Backend) -> Result<(), ModelError> {
        match self {
            Self::Llama(model) => model.preload_weights(backend),
            Self::Gemma4(model) => model.preload_weights(backend),
        }
    }

    pub(crate) fn new_cache(&self, capacity: usize) -> Result<Cache, ModelError> {
        match self {
            Self::Llama(model) => Ok(Cache::Llama(Box::new(model.new_cache(capacity)?))),
            Self::Gemma4(model) => Ok(Cache::Gemma4(Box::new(model.new_cache(capacity)?))),
        }
    }

    pub(crate) fn forward(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut Cache,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        match (self, cache) {
            (Self::Llama(model), Cache::Llama(cache)) => {
                model.forward(backend, tokens, cache, logits)
            }
            (Self::Gemma4(model), Cache::Gemma4(cache)) => {
                model.forward(backend, tokens, cache, logits)
            }
            _ => Err(ModelError::CacheMismatch),
        }
    }

    pub(crate) fn forward_embeddings(
        &self,
        backend: &dyn Backend,
        embeddings: &Tensor,
        cache: &mut Cache,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        match (self, cache) {
            (Self::Llama(model), Cache::Llama(cache)) => {
                model.forward_embeddings(backend, embeddings, cache, logits)
            }
            (Self::Gemma4(model), Cache::Gemma4(cache)) => {
                model.forward_embeddings(backend, embeddings, cache, logits)
            }
            _ => Err(ModelError::InvalidConfig(
                "embeddings externos ainda não suportados no Gemma 4",
            )),
        }
    }
}

impl Cache {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Llama(c) => c.len(),
            Self::Gemma4(c) => c.len(),
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        match self {
            Self::Llama(c) => c.capacity(),
            Self::Gemma4(c) => c.capacity(),
        }
    }

    pub(crate) fn reset(&mut self) {
        match self {
            Self::Llama(c) => c.reset(),
            Self::Gemma4(c) => c.reset(),
        }
    }
}
