//! Modelo Qwen4: carga do tronco, forward por token e logits.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufSet;

use crate::config::LlamaConfig;
use crate::error::ModelError;

use super::config::Qwen4Config;
use super::weights::Qwen4Weights;

/// Modelo Qwen4 com o tronco completo carregado dos shards.
///
/// O forward (ver [`super::forward`]) aplica embedding → PLE/HC/atenção/MoE
/// por camada → cabeça HC final, com o cache híbrido por sequência. Os logits
/// saem de `output.weight`, ou de `token_embd.weight` quando ela não existe.
pub struct Qwen4Model {
    pub(super) config: Qwen4Config,
    pub(super) weights: Qwen4Weights,
    /// Resumo no formato comum, usado por runtime, CLI e servidor.
    pub(super) summary: LlamaConfig,
    /// Tokens por chunk de prefill (micro-lote físico, `-ub`); inicializado
    /// de `LOBSTER_QWEN4_PREFILL_CHUNK` ou do padrão, reconfigurável via setter.
    pub(super) prefill_chunk: usize,
}

impl std::fmt::Debug for Qwen4Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Model")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Qwen4Model {
    /// Carrega e valida configuração e pesos do esqueleto a partir de um [`GgufSet`].
    ///
    /// # Errors
    ///
    /// Retorna erro de metadados inválidos, tensor ausente, forma divergente
    /// ou tipo não suportado.
    pub fn from_gguf(set: &GgufSet) -> Result<Self, ModelError> {
        Self::from_gguf_with_mtp(set, None)
    }

    /// Como [`from_gguf`](Self::from_gguf), mas o bloco MTP é lido de
    /// `mtp_set` quando informado: um GGUF separado só com a camada
    /// `blk.{n_layers}` (ex.: `mtp-Qwen4-35B-A3B-Q4_K.gguf`), para modelos
    /// principais distribuídos sem o bloco `nextn`. Quando o conjunto
    /// separado é informado, ele precisa conter o bloco.
    ///
    /// # Errors
    ///
    /// Retorna erro de metadados inválidos, tensor ausente, forma divergente
    /// ou tipo não suportado, inclusive no conjunto separado.
    pub fn from_gguf_with_mtp(
        set: &GgufSet,
        mtp_set: Option<&GgufSet>,
    ) -> Result<Self, ModelError> {
        let config = Qwen4Config::from_gguf(set)?;
        let weights = Qwen4Weights::load_with_mtp(set, &config, mtp_set)?;
        let summary = config.summary();
        Ok(Self {
            config,
            weights,
            summary,
            prefill_chunk: super::prefill::prefill_chunk(),
        })
    }

    /// Configuração validada do modelo.
    #[must_use]
    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Tokens por chunk de prefill atualmente configurados.
    #[must_use]
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// Define o tamanho do chunk de prefill (micro-lote físico, `-ub`).
    ///
    /// # Errors
    ///
    /// Retorna erro se `chunk` for zero.
    pub fn set_prefill_chunk(&mut self, chunk: usize) -> Result<(), ModelError> {
        if chunk == 0 {
            return Err(ModelError::InvalidConfig(
                "tamanho do lote de prefill deve ser maior que zero",
            ));
        }
        self.prefill_chunk = chunk;
        Ok(())
    }

    /// Indica se o bloco MTP (`nextn`) foi carregado.
    #[must_use]
    pub fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    /// Resumo da configuração no formato comum [`LlamaConfig`].
    #[must_use]
    pub fn summary(&self) -> &LlamaConfig {
        &self.summary
    }

    /// Pré-carrega no backend os pesos lineares densos do tronco.
    ///
    /// No CPU isso repacka Q4_K/Q6_K/Q8_0 durante a carga (fora do decode) e
    /// fecha o conjunto de pesos preparados; as pilhas de especialistas
    /// roteados ficam no kernel bruto, sem cópia extra em RAM. Deve ser
    /// chamado uma vez após a carga; erros do backend são propagados.
    pub fn preload_weights(&self, backend: &dyn Backend) -> Result<(), ModelError> {
        let linear = self.weights.linear_weights();
        backend.preload_weights(&linear)?;
        backend.preload_linear_weights(&linear)?;
        Ok(())
    }

    /// Tensores que o caminho híbrido mantém na GPU: os mixers HC (`down`,
    /// `up`, injeção e norma) e os pesos de atenção de todas as camadas —
    /// projeções `qkv`/`z`, `beta`/`alpha`, saída, conv, `dt`, `ssm_a` e norma
    /// com gate nas delta net; `q`/`k`/`v`/saída, normas e indexador nas QSA
    /// —, mais a cabeça HC final (`down`, `up`, norma), a saída
    /// (`output.weight` ou `token_embd`) e os pesos densos do bloco MTP
    /// (`eh_proj`, QSA, roteador/compartilhado e cabeça HC própria).
    pub(crate) fn dense_gpu_weights(&self) -> Vec<&Tensor> {
        let mut out = Vec::new();
        for block in &self.weights.blocks {
            block.attn_mix.push_plan_weights(&mut out);
            block.ffn_mix.push_plan_weights(&mut out);
            match &block.attn {
                super::blocks::AttentionWeights::Delta(layer) => {
                    layer.push_plan_weights(&mut out);
                }
                super::blocks::AttentionWeights::Qsa(layer) => {
                    layer.push_plan_weights(&mut out);
                }
            }
            block.ffn.push_plan_weights(&mut out);
        }
        if let Some(mtp) = &self.weights.mtp {
            // O passo de rascunho do MTP roda no plano com os mesmos pesos
            // densos do tronco (eh_proj, QSA, roteador, compartilhado e
            // cabeça HC); sem eles seriam reenviados a cada passo.
            mtp.push_plan_weights(&mut out);
        }
        self.weights.head.push_plan_weights(&mut out);
        out.push(
            self.weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.token_embd),
        );
        out
    }

    /// Pré-carrega os pesos do caminho híbrido: `gpu` recebe os pesos do
    /// plano (delta net, QSA, roteador e especialista compartilhado da MoE e
    /// cabeça); `cpu` prepara o restante (repack na carga). O CPU recebe a lista linear completa, inclusive os pesos que a
    /// GPU usa no decode: o prefill em lote roda no CPU e precisa do mesmo
    /// kernel empacotado do caminho só-CPU para manter paridade exata (o
    /// decode usa o kernel Q8_0 da GPU, que espelha o empacotado).
    ///
    /// # Errors
    ///
    /// Propaga erros de alocação, transferência ou limite dos backends.
    pub fn preload_hybrid(&self, cpu: &dyn Backend, gpu: &dyn Backend) -> Result<(), ModelError> {
        let gpu_weights = self.dense_gpu_weights();
        gpu.preload_weights(&gpu_weights)?;
        let linear = self.weights.linear_weights();
        cpu.preload_linear_weights(&linear)?;
        Ok(())
    }

    /// Traz ao cache do host o estado que só existe no plano Vulkan.
    ///
    /// No caminho híbrido, depois de um passo pelo plano, o estado delta net
    /// e o estado QSA (KV q4_0 e chaves do indexador) ficam no dispositivo.
    /// Este método lê tudo em um único commit. É no-op quando o host já é a
    /// cópia válida. Em backend sem plano, devolve erro se houver estado só
    /// no dispositivo.
    ///
    /// # Errors
    ///
    /// Propaga erro de backend, de plano ausente ou de leitura do estado.
    pub fn sync_cache_to_host(
        &self,
        gpu: &dyn Backend,
        cache: &mut super::Qwen4Cache,
    ) -> Result<(), ModelError> {
        super::device_forward::pull_device_state(self, gpu, cache)
    }

    /// Traz ao cache MTP do host o estado QSA que só existe no plano Vulkan.
    ///
    /// É o caminho de volta do passo híbrido do MTP para o lote/CPU: lê o
    /// KV q4_0 e as chaves do indexador em um único commit. No-op quando o
    /// host já é a cópia válida.
    ///
    /// # Errors
    ///
    /// Propaga erro de backend, de plano ausente ou de leitura do estado.
    pub fn sync_mtp_cache_to_host(
        &self,
        gpu: &dyn Backend,
        cache: &mut super::mtp_cache::Qwen4MtpCache,
    ) -> Result<(), ModelError> {
        super::device_forward::pull_mtp_state(self, gpu, cache)
    }

    /// Calcula os logits `[n_vocab]` a partir de um estado oculto F32.
    ///
    /// Usa `output.weight` ou, se ausente, reutiliza `token_embd.weight`.
    /// Erros: estado oculto com dimensão diferente de `n_embd` ou erro do backend.
    pub fn logits(&self, backend: &dyn Backend, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        let n_embd = self.config.n_embd;
        if hidden.len() != n_embd {
            return Err(ModelError::InvalidConfig(
                "estado oculto Qwen4 com dimensão inválida",
            ));
        }
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut input = Tensor::zeros_f32(Shape::new(vec![n_embd]))?;
        input
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("entrada de saída deve ser F32"))?
            .copy_from_slice(hidden);
        let mut logits = Tensor::zeros_f32(Shape::new(vec![self.config.n_vocab]))?;
        backend.mat_vec(output, &input, &mut logits)?;
        let data = logits
            .as_f32()
            .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
        Ok(data.to_vec())
    }

    /// Calcula os logits `[n_tokens, n_vocab]` de um lote de estados ocultos.
    ///
    /// `hidden` contém `n_tokens * n_embd` valores em ordem de linha; o
    /// resultado também é em ordem de linha. Lê `output.weight` uma única vez
    /// por lote, em vez de uma leitura por token.
    ///
    /// # Errors
    ///
    /// Retorna erro para lote vazio, dimensão divergente ou erro do backend.
    pub fn logits_batch(
        &self,
        backend: &dyn Backend,
        hidden: &[f32],
        n_tokens: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let n_embd = self.config.n_embd;
        let expected = n_tokens
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("lote de logits excede usize"))?;
        if n_tokens == 0 || hidden.len() != expected {
            return Err(ModelError::InvalidConfig(
                "lote de estados ocultos Qwen4 com dimensão inválida",
            ));
        }
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let input = Tensor::from_f32(Shape::new(vec![n_tokens, n_embd]), hidden.to_vec())?;
        let mut logits = Tensor::zeros_f32(Shape::new(vec![n_tokens, self.config.n_vocab]))?;
        backend.mat_mul(output, &input, &mut logits)?;
        let data = logits
            .as_f32()
            .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
        Ok(data.to_vec())
    }
}
