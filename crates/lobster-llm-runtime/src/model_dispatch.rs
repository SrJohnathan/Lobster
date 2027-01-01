//! Seleção da arquitetura sem acoplar o runtime aos kernels de cada modelo.

use lobster_core_backend::Backend;
use lobster_core_tensor::Tensor;
use lobster_llm_gguf::{GgufFile, GgufSet};
use lobster_llm_models::qwen4::{Qwen4Cache, Qwen4Model, Qwen4RecurrentSnapshot};
use lobster_llm_models::{
    Gemma4Cache, Gemma4Model, KvCache, KvCacheDtype, LlamaConfig, LlamaModel, ModelError,
};

mod mtp;

pub(crate) enum Model {
    Llama(Box<LlamaModel>),
    Gemma4(Box<Gemma4Model>),
    Qwen4(Box<Qwen4Model>),
}

pub(crate) enum Cache {
    Llama(Box<KvCache>),
    Gemma4(Box<Gemma4Cache>),
    Qwen4(Box<Qwen4Cache>),
}

/// Estado necessário para voltar o cache a um prefixo já processado.
///
/// O KV das posições anteriores ao prefixo não é copiado: ele permanece no
/// próprio cache da sessão e só as posições seguintes são sobrescritas. Para
/// o Qwen4, o estado recorrente (delta net e PLE) também é guardado.
pub(crate) struct CachePrefix {
    len: usize,
    qwen4: Option<Qwen4RecurrentSnapshot>,
}

impl Model {
    // A arquitetura declarada no GGUF determina o carregador; o conjunto cobre
    // tanto um arquivo único quanto os shards do Qwen4.
    pub(crate) fn load(set: &GgufSet) -> Result<Self, ModelError> {
        Self::load_with_mtp(set, None)
    }

    /// Como [`load`](Self::load), com o bloco MTP lido de um GGUF separado
    /// quando informado. O arquivo separado só existe para o Qwen4
    /// (`qwen4exp`); nas demais arquiteturas ele é erro explícito, para o
    /// `--mtp-file` nunca ser ignorado em silêncio.
    pub(crate) fn load_with_mtp(
        set: &GgufSet,
        mtp_set: Option<&GgufSet>,
    ) -> Result<Self, ModelError> {
        if set.metadata().get_str("general.architecture") == Some("qwen4exp") {
            Ok(Self::Qwen4(Box::new(Qwen4Model::from_gguf_with_mtp(
                set, mtp_set,
            )?)))
        } else if set.metadata().get_str("general.architecture") == Some("gemma4") {
            let Some(mtp_set) = mtp_set else {
                return Self::load_file(set.primary());
            };
            if mtp_set.metadata().get_str("general.architecture") != Some("gemma4-assistant") {
                return Err(ModelError::InvalidConfig(
                    "--mtp-file do Gemma 4 precisa ser gemma4-assistant",
                ));
            }
            Ok(Self::Gemma4(Box::new(Gemma4Model::from_gguf_with_mtp(
                set.primary(),
                mtp_set.primary(),
            )?)))
        } else if mtp_set.is_some() {
            Err(ModelError::InvalidConfig(
                "--mtp-file só é suportado para Gemma 4 e Qwen4",
            ))
        } else {
            Self::load_file(set.primary())
        }
    }

    // Carregador para um GGUF único (Llama ou Gemma 4).
    pub(crate) fn load_file(gguf: &GgufFile) -> Result<Self, ModelError> {
        match gguf.metadata().get_str("general.architecture") {
            Some("gemma4") => Ok(Self::Gemma4(Box::new(Gemma4Model::from_gguf(gguf)?))),
            Some("qwen4exp") => Err(ModelError::InvalidConfig(
                "Qwen4 exige o conjunto de shards; abra o modelo pelo caminho",
            )),
            _ => Ok(Self::Llama(Box::new(LlamaModel::from_gguf(gguf)?))),
        }
    }

    pub(crate) fn config(&self) -> &LlamaConfig {
        match self {
            Self::Llama(model) => model.config(),
            Self::Gemma4(model) => model.config().summary(),
            Self::Qwen4(model) => model.summary(),
        }
    }

    // Llama, Gemma 4 e Qwen4 pré-carregam os pesos lineares densos; no Qwen4
    // as pilhas de especialistas ficam de fora (ver `Qwen4Weights`).
    pub(crate) fn preload(&self, backend: &dyn Backend) -> Result<(), ModelError> {
        match self {
            Self::Llama(model) => model.preload_weights(backend),
            Self::Gemma4(model) => model.preload_weights(backend),
            Self::Qwen4(model) => model.preload_weights(backend),
        }
    }

    /// Tokens por chunk de prefill (micro-lote físico) da arquitetura.
    pub(crate) fn prefill_chunk(&self) -> usize {
        match self {
            Self::Llama(model) => model.prefill_chunk(),
            Self::Gemma4(model) => model.prefill_chunk(),
            Self::Qwen4(model) => model.prefill_chunk(),
        }
    }

    /// Define o tamanho do chunk de prefill (micro-lote físico, `-ub`).
    pub(crate) fn set_prefill_chunk(&mut self, chunk: usize) -> Result<(), ModelError> {
        match self {
            Self::Llama(model) => model.set_prefill_chunk(chunk),
            Self::Gemma4(model) => model.set_prefill_chunk(chunk),
            Self::Qwen4(model) => model.set_prefill_chunk(chunk),
        }
    }

    pub(crate) fn new_cache(&self, capacity: usize) -> Result<Cache, ModelError> {
        match self {
            Self::Llama(model) => Ok(Cache::Llama(Box::new(model.new_cache(capacity)?))),
            Self::Gemma4(model) => Ok(Cache::Gemma4(Box::new(model.new_cache(capacity)?))),
            Self::Qwen4(model) => Ok(Cache::Qwen4(Box::new(Qwen4Cache::new(
                model.config(),
                capacity,
            )?))),
        }
    }

    /// Cria o cache da arquitetura com os tipos de KV informados.
    pub(crate) fn new_cache_with_dtypes(
        &self,
        capacity: usize,
        keys_dtype: KvCacheDtype,
        values_dtype: KvCacheDtype,
    ) -> Result<Cache, ModelError> {
        match self {
            Self::Llama(model) => Ok(Cache::Llama(Box::new(model.new_cache_with_dtypes(
                capacity,
                keys_dtype,
                values_dtype,
            )?))),
            Self::Gemma4(model) => Ok(Cache::Gemma4(Box::new(model.new_cache_with_dtypes(
                capacity,
                keys_dtype,
                values_dtype,
            )?))),
            Self::Qwen4(model) => Ok(Cache::Qwen4(Box::new(Qwen4Cache::new_with_dtypes(
                model.config(),
                capacity,
                keys_dtype,
                values_dtype,
            )?))),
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
            (Self::Qwen4(model), Cache::Qwen4(cache)) => {
                // O Qwen4 devolve o oculto de cada token; os logits saem do
                // último deles.
                let hidden = model.forward_tokens(backend, tokens, cache)?;
                Self::qwen4_finish(model, backend, &hidden, logits)
            }
            _ => Err(ModelError::CacheMismatch),
        }
    }

    /// Pré-carrega o caminho híbrido (só Qwen4): os densos grandes da delta
    /// net e a cabeça na GPU, o restante no CPU.
    ///
    /// # Errors
    ///
    /// Retorna erro para arquitetura sem caminho híbrido ou erro do backend.
    pub(crate) fn preload_hybrid(
        &self,
        cpu: &dyn Backend,
        gpu: &dyn Backend,
    ) -> Result<(), ModelError> {
        match self {
            Self::Qwen4(model) => model.preload_hybrid(cpu, gpu),
            _ => Err(ModelError::InvalidConfig(
                "caminho híbrido só existe para o Qwen4",
            )),
        }
    }

    /// Executa o forward no caminho híbrido do Qwen4: tronco em `cpu` e
    /// densos grandes da delta net e cabeça em `gpu`.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::forward`], mais erro de arquitetura
    /// ou cache incompatível com o caminho híbrido.
    pub(crate) fn forward_hybrid(
        &self,
        cpu: &dyn Backend,
        gpu: &dyn Backend,
        tokens: &[u32],
        cache: &mut Cache,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        match (self, cache) {
            (Self::Qwen4(model), Cache::Qwen4(cache)) => {
                let hidden = model.forward_tokens_hybrid(cpu, gpu, tokens, cache)?;
                Self::qwen4_finish(model, gpu, &hidden, logits)
            }
            _ => Err(ModelError::InvalidConfig(
                "caminho híbrido só existe para o Qwen4",
            )),
        }
    }

    // Copia para `logits` os logits do último token do oculto Qwen4.
    fn qwen4_finish(
        model: &Qwen4Model,
        backend: &dyn Backend,
        hidden: &[f32],
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        let n_embd = model.config().n_embd;
        let last = hidden
            .len()
            .checked_sub(n_embd)
            .ok_or(ModelError::InvalidConfig("forward Qwen4 sem tokens"))?;
        let values = model.logits(backend, &hidden[last..])?;
        let data = logits
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
        if data.len() != values.len() {
            return Err(ModelError::InvalidConfig(
                "buffer de logits com vocabulário divergente",
            ));
        }
        data.copy_from_slice(&values);
        Ok(())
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
            (Self::Qwen4(_), _) => Err(ModelError::InvalidConfig(
                "embeddings externos ainda não suportados no Qwen4",
            )),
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
            Self::Qwen4(c) => c.len(),
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        match self {
            Self::Llama(c) => c.capacity(),
            Self::Gemma4(c) => c.capacity(),
            Self::Qwen4(c) => c.capacity(),
        }
    }

    pub(crate) fn reset(&mut self) {
        match self {
            Self::Llama(c) => c.reset(),
            Self::Gemma4(c) => c.reset(),
            Self::Qwen4(c) => c.reset(),
        }
    }

    /// Copia o estado necessário para reutilizar o prefixo atual.
    ///
    /// Para o Qwen4, o host precisa ser a cópia válida do estado recorrente
    /// (o chamador sincroniza o dispositivo antes).
    pub(crate) fn snapshot_prefix(&self) -> Result<CachePrefix, ModelError> {
        match self {
            Self::Llama(c) => Ok(CachePrefix {
                len: c.len(),
                qwen4: None,
            }),
            Self::Gemma4(c) => Ok(CachePrefix {
                len: c.len(),
                qwen4: None,
            }),
            Self::Qwen4(c) => Ok(CachePrefix {
                len: c.len(),
                qwen4: Some(c.snapshot_recurrent()),
            }),
        }
    }

    /// Volta o cache ao prefixo guardado, descartando o restante da sequência.
    ///
    /// O KV do prefixo continua no cache; para o Qwen4 o estado recorrente é
    /// restaurado e o estado do dispositivo é marcado como inválido para ser
    /// reenviado no próximo passo do plano.
    pub(crate) fn restore_prefix(&mut self, prefix: &CachePrefix) -> Result<(), ModelError> {
        match (self, prefix.qwen4.as_ref()) {
            (Self::Qwen4(cache), Some(recurrent)) => cache.restore_recurrent(recurrent, prefix.len),
            (Self::Qwen4(_), None) => Err(ModelError::InvalidConfig(
                "prefixo sem estado recorrente para cache Qwen4",
            )),
            (Self::Llama(cache), None) => cache.truncate(prefix.len),
            (Self::Gemma4(cache), None) => cache.truncate(prefix.len),
            (_, Some(_)) => Err(ModelError::InvalidConfig(
                "prefixo recorrente de outro modelo",
            )),
        }
    }
}
