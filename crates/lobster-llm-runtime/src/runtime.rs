//! Carregamento do modelo, sessões de inferência e geração de tokens.

use std::path::Path;

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::{GgufFile, GgufSet};
use lobster_llm_models::{KvCacheDtype, LlamaConfig, ModelError};

use crate::backend::{BackendKind, create_backend};
use crate::error::RuntimeError;
use crate::model_dispatch::{Cache, Model};
use crate::sampling::{GenerationConfig, SampledToken, Sampler};
use crate::vision::VisionBackend;

mod prefix;
mod speculative;
mod vision_runtime;

pub use prefix::SessionPrefix;

/// Motor de inferência para um modelo carregado e o backend escolhido.
///
/// O runtime instancia o backend escolhido (CPU por padrão, ou GPU Vulkan/WGPU
/// quando solicitado) e o mantém junto ao modelo. Cada [`Session`] tem KV cache
/// e buffer de logits próprios, de modo que um mesmo runtime pode atender
/// várias sessões sequencialmente.
pub struct Runtime {
    model: Model,
    backend: Box<dyn Backend>,
    /// Backend CPU do tronco no caminho híbrido do Qwen4: quando presente,
    /// `backend` (Vulkan) roda só os densos grandes da delta net e a cabeça.
    cpu_trunk: Option<Box<dyn Backend>>,
    backend_kind: BackendKind,
    /// Threads configuradas; o backend CPU usa no pool e o encoder visual no host.
    threads: usize,
    /// Backend escolhido para o encoder visual.
    vision_backend: VisionBackend,
    /// Backend Vulkan próprio do encoder quando o texto roda no CPU.
    vision_gpu: Option<Box<dyn Backend>>,
    /// Lote lógico configurado (`-b`); o chunk físico efetivo mora no modelo.
    batch_logical: Option<usize>,
    /// Tipos de armazenamento do KV das sessões criadas a partir daqui.
    kv_keys_dtype: KvCacheDtype,
    kv_values_dtype: KvCacheDtype,
    /// Tokens candidatos explícitos por rodada MTP; `None` usa o padrão do modelo.
    mtp_drafts: Option<usize>,
}

impl std::fmt::Debug for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runtime")
            .field("config", self.model.config())
            .finish_non_exhaustive()
    }
}

impl Runtime {
    /// Abre um arquivo GGUF no disco, carrega o modelo e usa o backend CPU em 1 thread.
    ///
    /// # Errors
    ///
    /// Retorna erro de leitura GGUF, arquitetura não suportada, metadados ou
    /// tensores inválidos.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        Self::open_with_threads(path, 1)
    }

    /// Abre um arquivo GGUF e configura o backend CPU com o número de threads.
    ///
    /// # Errors
    ///
    /// Retorna erro de leitura GGUF, modelo inválido ou falha ao criar o pool
    /// de threads.
    pub fn open_with_threads(path: impl AsRef<Path>, threads: usize) -> Result<Self, RuntimeError> {
        let set = GgufSet::open(path)?;
        Self::from_gguf_set_with_threads(&set, threads)
    }

    /// Abre um arquivo GGUF e seleciona explicitamente o backend.
    ///
    /// `threads` só se aplica ao backend CPU; para Vulkan e WGPU é ignorado.
    ///
    /// # Errors
    ///
    /// Retorna erro de leitura GGUF, modelo inválido, pool de threads inválido
    /// ou falha ao inicializar o backend GPU escolhido.
    pub fn open_with_backend(
        path: impl AsRef<Path>,
        backend: BackendKind,
        threads: usize,
    ) -> Result<Self, RuntimeError> {
        let set = GgufSet::open(path)?;
        Self::from_gguf_set_with_backend(&set, backend, threads)
    }

    /// Abre um arquivo GGUF e seleciona explicitamente o backend, com um
    /// orçamento fixo opcional de cache de pesos para o Vulkan (em bytes).
    ///
    /// `None` mantém o orçamento automático (ou `LOBSTER_VULKAN_CACHE_MB`);
    /// o valor só se aplica ao [`BackendKind::Vulkan`].
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`open_with_backend`](Self::open_with_backend).
    pub fn open_with_backend_and_cache_budget(
        path: impl AsRef<Path>,
        backend: BackendKind,
        threads: usize,
        vulkan_cache_bytes: Option<u64>,
    ) -> Result<Self, RuntimeError> {
        let set = GgufSet::open(path)?;
        Self::from_gguf_set_with_backend_and_cache_budget(
            &set,
            backend,
            threads,
            vulkan_cache_bytes,
        )
    }

    /// Carrega o modelo a partir de um conjunto de shards com backend CPU em 1 thread.
    ///
    /// Aceita arquivo único ou conjunto dividido, inclusive o Qwen4 de dois
    /// shards.
    ///
    /// # Errors
    ///
    /// Retorna erro de arquitetura não suportada, metadados ou tensores
    /// inválidos, ou tipos não suportados.
    pub fn from_gguf_set(set: &GgufSet) -> Result<Self, RuntimeError> {
        Self::from_gguf_set_with_threads(set, 1)
    }

    /// Carrega o modelo a partir de um conjunto de shards com o número de threads.
    ///
    /// # Errors
    ///
    /// Retorna erro de arquitetura não suportada, modelo inválido ou falha ao
    /// criar o pool de threads.
    pub fn from_gguf_set_with_threads(set: &GgufSet, threads: usize) -> Result<Self, RuntimeError> {
        Self::from_gguf_set_with_backend(set, BackendKind::Cpu, threads)
    }

    /// Carrega o modelo a partir de um conjunto de shards com backend explícito.
    ///
    /// `threads` só se aplica ao backend CPU; para Vulkan e WGPU é ignorado.
    ///
    /// # Errors
    ///
    /// Retorna erro de arquitetura não suportada, modelo inválido, pool de
    /// threads inválido ou falha ao inicializar o backend GPU escolhido.
    pub fn from_gguf_set_with_backend(
        set: &GgufSet,
        backend: BackendKind,
        threads: usize,
    ) -> Result<Self, RuntimeError> {
        let model = Model::load(set)?;
        Self::build(model, backend, threads, None)
    }

    /// Carrega o modelo a partir de um conjunto de shards com backend
    /// explícito e orçamento opcional de cache de pesos Vulkan (em bytes).
    ///
    /// `None` mantém o orçamento automático (ou `LOBSTER_VULKAN_CACHE_MB`);
    /// o valor só se aplica ao [`BackendKind::Vulkan`].
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de
    /// [`from_gguf_set_with_backend`](Self::from_gguf_set_with_backend).
    pub fn from_gguf_set_with_backend_and_cache_budget(
        set: &GgufSet,
        backend: BackendKind,
        threads: usize,
        vulkan_cache_bytes: Option<u64>,
    ) -> Result<Self, RuntimeError> {
        Self::from_gguf_set_with_backend_and_mtp_and_cache_budget(
            set,
            backend,
            threads,
            None,
            vulkan_cache_bytes,
        )
    }

    /// Abre o modelo principal e um GGUF separado só com o bloco MTP do
    /// Qwen4 (ex.: `mtp-Qwen4-35B-A3B-Q4_K.gguf`), com backend explícito.
    ///
    /// O conjunto separado só é consultado para o bloco `nextn` do Qwen4;
    /// metadados e tronco vêm do arquivo principal. Útil para distribuições
    /// em que o modelo não embute o bloco MTP.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`open_with_backend`](Self::open_with_backend),
    /// mais erro se o arquivo MTP separado não contiver o bloco.
    pub fn open_with_backend_and_mtp(
        path: impl AsRef<Path>,
        mtp_path: impl AsRef<Path>,
        backend: BackendKind,
        threads: usize,
    ) -> Result<Self, RuntimeError> {
        let set = GgufSet::open(path)?;
        let mtp_set = GgufSet::open(mtp_path)?;
        Self::from_gguf_set_with_backend_and_mtp(&set, backend, threads, Some(&mtp_set))
    }

    /// Como [`from_gguf_set_with_backend`](Self::from_gguf_set_with_backend),
    /// com o bloco MTP lido de `mtp_set` quando informado.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`from_gguf_set_with_backend`](Self::from_gguf_set_with_backend),
    /// mais erro se o conjunto separado não contiver o bloco `nextn`.
    pub fn from_gguf_set_with_backend_and_mtp(
        set: &GgufSet,
        backend: BackendKind,
        threads: usize,
        mtp_set: Option<&GgufSet>,
    ) -> Result<Self, RuntimeError> {
        Self::from_gguf_set_with_backend_and_mtp_and_cache_budget(
            set, backend, threads, mtp_set, None,
        )
    }

    /// Como [`from_gguf_set_with_backend_and_mtp`](Self::from_gguf_set_with_backend_and_mtp),
    /// com orçamento opcional de cache de pesos Vulkan (em bytes).
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de
    /// [`from_gguf_set_with_backend_and_mtp`](Self::from_gguf_set_with_backend_and_mtp).
    pub fn from_gguf_set_with_backend_and_mtp_and_cache_budget(
        set: &GgufSet,
        backend: BackendKind,
        threads: usize,
        mtp_set: Option<&GgufSet>,
        vulkan_cache_bytes: Option<u64>,
    ) -> Result<Self, RuntimeError> {
        let model = Model::load_with_mtp(set, mtp_set)?;
        Self::build(model, backend, threads, vulkan_cache_bytes)
    }

    /// Carrega o modelo a partir de um GGUF já aberto com backend CPU em 1 thread.
    ///
    /// # Errors
    ///
    /// Retorna erro para arquitetura não suportada, metadados ou tensores
    /// inválidos, ou tipos não suportados.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, RuntimeError> {
        Self::from_gguf_with_threads(gguf, 1)
    }

    /// Carrega o modelo a partir de um GGUF já aberto com o número de threads.
    ///
    /// # Errors
    ///
    /// Retorna erro para arquitetura não suportada, metadados ou tensores
    /// inválidos, tipos não suportados ou falha ao criar o pool de threads.
    pub fn from_gguf_with_threads(gguf: &GgufFile, threads: usize) -> Result<Self, RuntimeError> {
        Self::from_gguf_with_backend(gguf, BackendKind::Cpu, threads)
    }

    /// Carrega o modelo a partir de um GGUF já aberto com backend explícito.
    ///
    /// `threads` só se aplica ao backend CPU; para Vulkan e WGPU é ignorado.
    ///
    /// # Errors
    ///
    /// Retorna erro para arquitetura não suportada, metadados ou tensores
    /// inválidos, tipos não suportados, pool de threads inválido ou falha ao
    /// inicializar o backend GPU escolhido.
    pub fn from_gguf_with_backend(
        gguf: &GgufFile,
        backend: BackendKind,
        threads: usize,
    ) -> Result<Self, RuntimeError> {
        let model = Model::load_file(gguf)?;
        Self::build(model, backend, threads, None)
    }

    // Selecione o backend, pré-carrega os pesos e monta o runtime.
    fn build(
        model: Model,
        backend: BackendKind,
        threads: usize,
        vulkan_cache_bytes: Option<u64>,
    ) -> Result<Self, RuntimeError> {
        let selected = create_backend(backend, threads, vulkan_cache_bytes)?;
        // No Qwen4 o Vulkan roda só os densos grandes da delta net e a cabeça
        // (caminho híbrido); o tronco (PLE, HC, MoE, QSA) fica no CPU, que usa
        // `threads`.
        let mut cpu_trunk = None;
        let mut kv_default = KvCacheDtype::F32;
        if backend == BackendKind::Vulkan && matches!(model, Model::Qwen4(_)) {
            let cpu = create_backend(BackendKind::Cpu, threads, None)?;
            model.preload_hybrid(cpu.as_ref(), selected.as_ref())?;
            cpu_trunk = Some(cpu);
            // As camadas QSA do Qwen4 híbrido mantêm K/V em q4_0 no
            // dispositivo (e o mesmo formato no host, para o prefill em lote);
            // o padrão F32 cai no caminho F1 só-CPU.
            kv_default = KvCacheDtype::Q4_0;
        } else {
            model.preload(selected.as_ref())?;
        }
        // O WGPU compila/aciona pipelines sob demanda no primeiro uso; um
        // forward mínimo na carga move esse custo para fora do primeiro
        // prefill do usuário.
        if backend == BackendKind::Wgpu && model.config().n_vocab > 0 {
            let mut warm_cache = model.new_cache(1)?;
            let mut warm_logits = Tensor::zeros_f32(Shape::new(vec![model.config().n_vocab]))?;
            model.forward(selected.as_ref(), &[0], &mut warm_cache, &mut warm_logits)?;
        }
        Ok(Self {
            model,
            backend: selected,
            cpu_trunk,
            backend_kind: backend,
            threads,
            vision_backend: VisionBackend::Auto,
            vision_gpu: None,
            batch_logical: None,
            kv_keys_dtype: kv_default,
            kv_values_dtype: kv_default,
            mtp_drafts: None,
        })
    }

    /// Configuração do modelo carregado.
    #[must_use]
    pub fn config(&self) -> &LlamaConfig {
        self.model.config()
    }

    /// Backend concreto em uso pelo runtime.
    #[must_use]
    pub fn backend_kind(&self) -> BackendKind {
        self.backend_kind
    }

    /// Define o backend usado pelo encoder visual.
    ///
    /// `VisionBackend::Gpu` com o texto no CPU cria um backend Vulkan próprio
    /// para o encoder. Se a GPU não estiver disponível, o encoder segue no CPU
    /// e um aviso é impresso no stderr; a requisição não falha.
    pub fn set_vision_backend(&mut self, choice: VisionBackend) {
        self.vision_backend = choice;
        self.vision_gpu = None;
        if choice == VisionBackend::Gpu && self.backend_kind == BackendKind::Cpu {
            match create_backend(BackendKind::Vulkan, self.threads, None) {
                Ok(backend) => self.vision_gpu = Some(backend),
                Err(err) => {
                    eprintln!("aviso: encoder visual sem GPU ({err}); usando CPU")
                }
            }
        }
    }

    /// Backend escolhido para o encoder visual.
    #[must_use]
    pub fn vision_backend(&self) -> VisionBackend {
        self.vision_backend
    }

    /// Tokens por chunk de prefill (micro-lote físico, `-ub`) em vigor.
    #[must_use]
    pub fn prefill_chunk(&self) -> usize {
        self.model.prefill_chunk()
    }

    /// Lote lógico configurado (`-b`), quando informado via
    /// [`set_batch_sizes`](Self::set_batch_sizes).
    #[must_use]
    pub fn batch_logical(&self) -> Option<usize> {
        self.batch_logical
    }

    /// Configura os tamanhos de lote (equivalente a `-b`/`-ub` do llama.cpp).
    ///
    /// `physical` é o micro-lote efetivamente processado por passo de
    /// prefill; `logical` é validado como teto (`>= physical`). Campos
    /// `None` mantêm o valor atual (o físico começa no padrão do modelo).
    /// Deve ser chamado antes de criar sessões com
    /// [`new_session`](Self::new_session) para valer desde o primeiro token.
    ///
    /// Retorna o tamanho físico efetivo.
    ///
    /// # Errors
    ///
    /// Retorna erro se o lote físico for zero ou menor que o lógico pedido.
    pub fn set_batch_sizes(
        &mut self,
        logical: Option<usize>,
        physical: Option<usize>,
    ) -> Result<usize, RuntimeError> {
        let physical = physical.unwrap_or(self.model.prefill_chunk());
        let logical = logical.unwrap_or(physical);
        if logical < physical {
            return Err(ModelError::InvalidConfig(
                "lote lógico (-b) deve ser maior ou igual ao micro-lote (-ub)",
            )
            .into());
        }
        self.model.set_prefill_chunk(physical)?;
        self.batch_logical = Some(logical);
        Ok(physical)
    }

    /// Define os tipos de armazenamento do KV cache de sessões futuras
    /// (equivalente a `--cache-type-k`/`--cache-type-v`). Campos `None`
    /// mantêm o tipo atual; sessões já criadas não são afetadas.
    ///
    /// # Errors
    ///
    /// Retorna erro se um formato quantizado não couber no `head_dim`.
    pub fn set_kv_cache_dtypes(
        &mut self,
        keys: Option<KvCacheDtype>,
        values: Option<KvCacheDtype>,
    ) -> Result<(), RuntimeError> {
        let head_dim = self.model.config().head_dim;
        if let Some(dtype) = keys {
            dtype.validate_head_dim(head_dim)?;
            self.kv_keys_dtype = dtype;
        }
        if let Some(dtype) = values {
            dtype.validate_head_dim(head_dim)?;
            self.kv_values_dtype = dtype;
        }
        Ok(())
    }

    /// Tipos de KV configurados para as próximas sessões.
    #[must_use]
    pub fn kv_cache_dtypes(&self) -> (KvCacheDtype, KvCacheDtype) {
        (self.kv_keys_dtype, self.kv_values_dtype)
    }

    /// Define quantos tokens candidatos o assistant MTP propõe por rodada.
    ///
    /// Valores aceitos vão de 1 a 16. Isso controla tokens candidatos,
    /// não a quantidade de camadas internas do assistant. Sem esta chamada,
    /// Gemma 4 usa 1 e Qwen4 mantém sua configuração padrão.
    ///
    /// # Errors
    ///
    /// Retorna erro se `drafts` estiver fora de `1..=16`.
    pub fn set_mtp_drafts(&mut self, drafts: usize) -> Result<(), RuntimeError> {
        if !(1..=16).contains(&drafts) {
            return Err(ModelError::InvalidConfig("--mtp-draft precisa estar entre 1 e 16").into());
        }
        if !self.model.has_mtp() {
            return Err(
                ModelError::InvalidConfig("--mtp-draft exige um assistant MTP carregado").into(),
            );
        }
        self.mtp_drafts = Some(drafts);
        Ok(())
    }

    /// Cria uma sessão vazia com KV cache de capacidade `capacity`.
    ///
    /// O cache usa os tipos definidos por
    /// [`set_kv_cache_dtypes`](Self::set_kv_cache_dtypes) (F32 por padrão;
    /// q4_0 no Qwen4 híbrido com Vulkan).
    ///
    /// # Errors
    ///
    /// Retorna erro se a capacidade for zero ou se a alocação falhar.
    pub fn new_session(&self, capacity: usize) -> Result<Session, RuntimeError> {
        let cache =
            self.model
                .new_cache_with_dtypes(capacity, self.kv_keys_dtype, self.kv_values_dtype)?;
        let logits = Tensor::zeros_f32(Shape::new(vec![self.model.config().n_vocab]))?;
        Ok(Session { cache, logits })
    }

    /// Executa o forward dos tokens e atualiza o cache e os logits da sessão.
    ///
    /// Os tokens são processados a partir da posição atual do cache; ao final,
    /// `session.logits()` contém os logits do último token informado.
    ///
    /// # Errors
    ///
    /// Retorna erro para lista vazia, token fora do vocabulário, cache cheio
    /// ou erro do backend.
    pub fn forward(&self, session: &mut Session, tokens: &[u32]) -> Result<(), RuntimeError> {
        if let Some(cpu) = &self.cpu_trunk {
            self.model.forward_hybrid(
                cpu.as_ref(),
                self.backend.as_ref(),
                tokens,
                &mut session.cache,
                &mut session.logits,
            )?;
        } else {
            self.model.forward(
                self.backend.as_ref(),
                tokens,
                &mut session.cache,
                &mut session.logits,
            )?;
        }
        Ok(())
    }

    /// Insere embeddings F32 na sequência atual, avançando o cache por linha.
    ///
    /// # Errors
    ///
    /// Retorna erro para dimensões incompatíveis ou falta de espaço no cache.
    pub fn forward_embeddings(
        &self,
        session: &mut Session,
        embeddings: &Tensor,
    ) -> Result<(), RuntimeError> {
        self.model.forward_embeddings(
            self.backend.as_ref(),
            embeddings,
            &mut session.cache,
            &mut session.logits,
        )?;
        Ok(())
    }

    /// Processa os tokens e retorna o token mais provável em seguida (greedy).
    ///
    /// Empates são resolvidos pelo menor índice de token; valores `NaN` são
    /// ignorados.
    ///
    /// # Errors
    ///
    /// Retorna erro de forward ou se os logits não contiverem nenhum valor
    /// numérico.
    pub fn greedy_next(&self, session: &mut Session, tokens: &[u32]) -> Result<u32, RuntimeError> {
        self.forward(session, tokens)?;
        greedy_token(&session.logits)
    }

    /// Gera até `max_new_tokens` tokens greedy a partir de `prompt`.
    ///
    /// O cache da sessão é avançado por todos os tokens do prompt e pelos
    /// tokens gerados; a sessão deve começar vazia ou ser reiniciada antes de
    /// uma nova sequência.
    ///
    /// # Errors
    ///
    /// Retorna erro para prompt vazio, token fora do vocabulário, cache cheio
    /// ou erro do backend.
    pub fn generate_greedy(
        &self,
        session: &mut Session,
        prompt: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        if prompt.is_empty() {
            return Err(ModelError::EmptyPrompt.into());
        }
        self.forward(session, prompt)?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        for step in 0..max_new_tokens {
            let next = greedy_token(&session.logits)?;
            generated.push(next);
            if step + 1 < max_new_tokens {
                self.forward(session, &[next])?;
            }
        }
        Ok(generated)
    }

    /// Gera tokens a partir de `prompt` com a configuração de amostragem dada.
    ///
    /// O callback `on_token` recebe cada token emitido (exceto EOS) e retorna
    /// `true` para continuar ou `false` para cancelar a geração. O cache é
    /// avançado pelo prompt e por todos os tokens gerados, exceto o último
    /// quando a geração para por limite, cancelamento ou EOS (o próximo
    /// `forward` deve receber esse token se a sequência continuar).
    ///
    /// # Errors
    ///
    /// Retorna erro para prompt vazio, parâmetros de amostragem inválidos,
    /// token fora do vocabulário, cache cheio ou erro do backend.
    pub fn generate<F>(
        &self,
        session: &mut Session,
        prompt: &[u32],
        config: &GenerationConfig,
        on_token: F,
    ) -> Result<Vec<u32>, RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt.is_empty() {
            return Err(ModelError::EmptyPrompt.into());
        }
        let sampler = Sampler::new(config.sampling.clone())?;
        if self.can_use_gemma4_mtp(session, &config.sampling) {
            return self.generate_gemma4_mtp(session, prompt, config, on_token);
        }
        if self.can_use_qwen4_mtp(session, &config.sampling) {
            return self.generate_qwen4_mtp(session, prompt, config, sampler, on_token);
        }
        self.forward(session, prompt)?;
        self.sample_prefilled(session, prompt, config, sampler, on_token)
    }

    /// Continua uma sessão já preenchida com texto ou embeddings de mídia.
    ///
    /// `context` contém os IDs de texto usados nas penalidades de amostragem.
    ///
    /// # Errors
    ///
    /// Retorna erro se a sessão estiver vazia ou a geração falhar.
    pub fn generate_prefilled<F>(
        &self,
        session: &mut Session,
        context: &[u32],
        config: &GenerationConfig,
        on_token: F,
    ) -> Result<Vec<u32>, RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        if session.is_empty() {
            return Err(ModelError::EmptyPrompt.into());
        }
        let sampler = Sampler::new(config.sampling.clone())?;
        self.sample_prefilled(session, context, config, sampler, on_token)
    }

    /// Gera tokens com logprobs continuando uma sessão já preenchida.
    ///
    /// Usado após [`Self::prefill_vision`]; `context` são os tokens de texto
    /// usados nas penalidades de amostragem.
    ///
    /// # Errors
    ///
    /// Retorna erro se a sessão estiver vazia ou a amostragem falhar.
    pub fn generate_prefilled_with_logprobs<F>(
        &self,
        session: &mut Session,
        context: &[u32],
        config: &GenerationConfig,
        top_logprobs: usize,
        on_token: F,
    ) -> Result<Vec<u32>, RuntimeError>
    where
        F: FnMut(&SampledToken) -> bool,
    {
        if session.is_empty() {
            return Err(ModelError::EmptyPrompt.into());
        }
        let sampler = Sampler::new(config.sampling.clone())?;
        self.sample_prefilled_with_logprobs(
            session,
            context,
            config,
            sampler,
            top_logprobs,
            on_token,
        )
    }

    /// Gera tokens devolvendo, para cada um, logprob e os principais candidatos.
    ///
    /// `top_logprobs` limita a lista `top_logprobs` de cada [`SampledToken`]
    /// (`0` devolve só a logprob do token escolhido). O callback recebe o token
    /// já amostrado e retorna `false` para cancelar. O cache é avançado como em
    /// [`Self::generate`].
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`Self::generate`].
    pub fn generate_with_logprobs<F>(
        &self,
        session: &mut Session,
        prompt: &[u32],
        config: &GenerationConfig,
        top_logprobs: usize,
        on_token: F,
    ) -> Result<Vec<u32>, RuntimeError>
    where
        F: FnMut(&SampledToken) -> bool,
    {
        if prompt.is_empty() {
            return Err(ModelError::EmptyPrompt.into());
        }
        let sampler = Sampler::new(config.sampling.clone())?;
        if self.can_use_qwen4_mtp(session, &config.sampling) {
            return self.generate_qwen4_mtp_with_logprobs(
                session,
                prompt,
                config,
                sampler,
                top_logprobs,
                on_token,
            );
        }
        self.forward(session, prompt)?;
        self.sample_prefilled_with_logprobs(
            session,
            prompt,
            config,
            sampler,
            top_logprobs,
            on_token,
        )
    }

    // A amostragem usa os logits já presentes, inclusive após uma imagem.
    fn sample_prefilled<F>(
        &self,
        session: &mut Session,
        context: &[u32],
        config: &GenerationConfig,
        mut sampler: Sampler,
        mut on_token: F,
    ) -> Result<Vec<u32>, RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        let mut context = context.to_vec();
        let mut generated = Vec::with_capacity(config.max_new_tokens);
        for _ in 0..config.max_new_tokens {
            let next = sampler.sample(session.logits_values(), &context)?;
            if config.eos_tokens.contains(&next) {
                break;
            }
            generated.push(next);
            context.push(next);
            let keep_going = on_token(next);
            if !keep_going || generated.len() >= config.max_new_tokens {
                break;
            }
            self.forward(session, &[next])?;
        }
        Ok(generated)
    }

    // Variante de `sample_prefilled` que devolve logprobs por token.
    fn sample_prefilled_with_logprobs<F>(
        &self,
        session: &mut Session,
        context: &[u32],
        config: &GenerationConfig,
        mut sampler: Sampler,
        top_logprobs: usize,
        mut on_token: F,
    ) -> Result<Vec<u32>, RuntimeError>
    where
        F: FnMut(&SampledToken) -> bool,
    {
        let mut context = context.to_vec();
        let mut generated = Vec::with_capacity(config.max_new_tokens);
        for _ in 0..config.max_new_tokens {
            let sampled =
                sampler.sample_with_logprobs(session.logits_values(), &context, top_logprobs)?;
            let next = sampled.token;
            if config.eos_tokens.contains(&next) {
                break;
            }
            generated.push(next);
            context.push(next);
            let keep_going = on_token(&sampled);
            if !keep_going || generated.len() >= config.max_new_tokens {
                break;
            }
            self.forward(session, &[next])?;
        }
        Ok(generated)
    }
}

/// Sessão de inferência com KV cache e logits próprios.
pub struct Session {
    cache: Cache,
    logits: Tensor,
}

impl Session {
    /// Quantidade de tokens já processados no cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Indica se nenhum token foi processado na sessão.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cache.len() == 0
    }

    /// Capacidade máxima de tokens do KV cache.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    /// Reinicia o cache para iniciar uma nova sequência.
    pub fn reset(&mut self) {
        self.cache.reset();
    }

    /// Logits em F32 do último forward, com forma `[n_vocab]`.
    #[must_use]
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }

    /// Valores dos logits do último forward.
    #[must_use]
    pub fn logits_values(&self) -> &[f32] {
        self.logits.as_f32().unwrap_or(&[])
    }
}

/// Escolhe o índice do maior logit finito, mantendo o menor índice em empates.
fn greedy_token(logits: &Tensor) -> Result<u32, RuntimeError> {
    let values = logits
        .as_f32()
        .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
    let mut best: Option<(usize, f32)> = None;
    for (index, &value) in values.iter().enumerate() {
        if value.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, current)| value > current) {
            best = Some((index, value));
        }
    }
    let (index, _) = best.ok_or(ModelError::InvalidConfig("logits sem valores numéricos"))?;
    u32::try_from(index).map_err(|_| ModelError::InvalidConfig("índice de token excede u32").into())
}
