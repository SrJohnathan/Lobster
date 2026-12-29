//! Arquitetura Llama: carregamento de pesos, KV cache e forward de um token.

use lobster_core_backend::{Backend, RopeParams};
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufFile;

use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::kv_cache::KvCache;
use crate::prefill::PREFILL_CHUNK;
use crate::weights::LlamaWeights;
use crate::workspace::Workspace;

/// Modelo Llama carregado do GGUF, pronto para executar com qualquer backend.
///
/// O modelo não conhece nem instancia backends concretos: cada chamada a
/// [`forward`](Self::forward) recebe um `&dyn Backend`. Aceita pesos F32, F16
/// e quantizados (Q8_0, Q4_0, Q4_K e Q6_K).
pub struct LlamaModel {
    pub(crate) config: LlamaConfig,
    pub(crate) weights: LlamaWeights,
    /// Tokens por lote de prefill (micro-lote físico); padrão
    /// [`PREFILL_CHUNK`]. Configurável via `set_prefill_chunk`
    /// (equivalente ao `-ub` do llama.cpp).
    pub(crate) prefill_chunk: usize,
}

impl std::fmt::Debug for LlamaModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlamaModel")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl LlamaModel {
    /// Carrega a configuração e os pesos de um arquivo GGUF com arquitetura `llama`.
    ///
    /// # Errors
    ///
    /// Retorna erro para arquitetura diferente, metadados inválidos, tensores
    /// ausentes/forma incompatível ou tipos quantizados (ainda não suportados).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, ModelError> {
        let config = LlamaConfig::from_gguf(gguf)?;
        if config.architecture == crate::Architecture::Gemma4 {
            return Err(ModelError::InvalidConfig("use Gemma4Model para Gemma 4"));
        }
        let weights = LlamaWeights::load(gguf, &config)?;
        Ok(Self {
            config,
            weights,
            prefill_chunk: PREFILL_CHUNK,
        })
    }

    /// Tokens por lote de prefill atualmente configurados.
    #[must_use]
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// Define o tamanho do lote de prefill (micro-lote físico, `-ub`).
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

    /// Configuração do modelo.
    #[must_use]
    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    /// Pré-carrega todos os pesos do modelo no backend, quando suportado.
    ///
    /// Backends sem cache ou sem transferência em lote ignoram a chamada; nos
    /// demais, os pesos ficam prontos para o primeiro `forward`.
    ///
    /// # Errors
    ///
    /// Retorna erro de backend ao alocar ou transferir os pesos.
    pub fn preload_weights(&self, backend: &dyn Backend) -> Result<(), ModelError> {
        let mut weights: Vec<&Tensor> = Vec::new();
        weights.push(&self.weights.token_embd);
        weights.push(&self.weights.output_norm);
        if let Some(output) = &self.weights.output {
            weights.push(output);
        }
        for layer in &self.weights.layers {
            weights.push(&layer.attn_norm);
            weights.push(&layer.attn_q);
            weights.push(&layer.attn_k);
            weights.push(&layer.attn_v);
            if let Some(bias) = &layer.attn_q_bias {
                weights.push(bias);
            }
            if let Some(bias) = &layer.attn_k_bias {
                weights.push(bias);
            }
            if let Some(bias) = &layer.attn_v_bias {
                weights.push(bias);
            }
            weights.push(&layer.attn_output);
            weights.push(&layer.ffn_norm);
            weights.push(&layer.ffn_gate);
            weights.push(&layer.ffn_up);
            weights.push(&layer.ffn_down);
        }
        backend.preload_weights(&weights)?;
        // Matrizes consumidas por mat_vec/mat_mul: o backend pode prepará-las
        // na carga (o CPU repacka Q4_K em 8×8, por exemplo).
        let mut linear: Vec<&Tensor> = Vec::with_capacity(self.weights.layers.len() * 7 + 1);
        linear.push(
            self.weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.token_embd),
        );
        for layer in &self.weights.layers {
            linear.push(&layer.attn_q);
            linear.push(&layer.attn_k);
            linear.push(&layer.attn_v);
            linear.push(&layer.attn_output);
            linear.push(&layer.ffn_gate);
            linear.push(&layer.ffn_up);
            linear.push(&layer.ffn_down);
        }
        backend.preload_linear_weights(&linear)?;
        Ok(())
    }

    /// Cria um KV cache vazio com a capacidade informada para este modelo.
    ///
    /// # Errors
    ///
    /// Retorna erro se a capacidade for zero ou a alocação falhar.
    pub fn new_cache(&self, capacity: usize) -> Result<KvCache, ModelError> {
        KvCache::new(&self.config, capacity)
    }

    /// Cria um KV cache com tipos de armazenamento independentes para K e V.
    ///
    /// # Errors
    ///
    /// Retorna erro se a capacidade for zero ou se um formato quantizado
    /// não couber no `head_dim`.
    pub fn new_cache_with_dtypes(
        &self,
        capacity: usize,
        keys_dtype: crate::KvCacheDtype,
        values_dtype: crate::KvCacheDtype,
    ) -> Result<KvCache, ModelError> {
        KvCache::new_with_dtypes(&self.config, capacity, keys_dtype, values_dtype)
    }

    /// Executa o forward dos tokens informados e escreve os logits do último token.
    ///
    /// Um único token usa o caminho de decodificação; prompts com vários tokens
    /// são processados em lotes de até `self.prefill_chunk` tokens (prefill em
    /// lote, com atenção causal) a partir de `cache.len()`. O cache é avançado
    /// ao final de cada lote. A saída `logits` deve ter forma `[n_vocab]`.
    ///
    /// # Errors
    ///
    /// Retorna erro para prompt vazio, token fora do vocabulário, cache
    /// incompatível ou cheio, forma de `logits` incorreta ou erro do backend.
    pub fn forward(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut KvCache,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::EmptyPrompt);
        }
        if !cache.matches(&self.config) {
            return Err(ModelError::CacheMismatch);
        }
        let expected_logits = vec![self.config.n_vocab];
        if logits.shape().dims() != expected_logits {
            return Err(ModelError::TensorShapeMismatch {
                name: "logits".to_owned(),
                expected: expected_logits,
                actual: logits.shape().dims().to_vec(),
            });
        }

        for &token in tokens {
            if token as usize >= self.config.n_vocab {
                return Err(ModelError::TokenOutOfRange {
                    token,
                    vocab: self.config.n_vocab,
                });
            }
        }
        if cache.len() + tokens.len() > cache.capacity() {
            return Err(ModelError::ContextLengthExceeded {
                capacity: cache.capacity(),
            });
        }

        let output_weight = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        if tokens.len() == 1 {
            if crate::device_forward::forward_token_plan(
                self,
                backend,
                tokens[0] as usize,
                cache,
                output_weight,
                logits,
            )? {
                return Ok(());
            }
            let mut workspace = match cache.take_workspace() {
                Some(workspace) => workspace,
                None => Workspace::new(&self.config)?,
            };
            let result = self.forward_token(
                backend,
                tokens[0] as usize,
                cache,
                &mut workspace,
                output_weight,
                logits,
            );
            cache.put_workspace(workspace);
            result?;
            return Ok(());
        }
        for chunk in tokens.chunks(self.prefill_chunk) {
            if !crate::device_forward::forward_batch_plan(
                self,
                backend,
                chunk,
                cache,
                output_weight,
                logits,
            )? {
                self.forward_batch(backend, chunk, cache, output_weight, logits)?;
            }
        }
        Ok(())
    }

    /// Processa um token na posição atual do cache e grava os logits.
    fn forward_token(
        &self,
        backend: &dyn Backend,
        token: usize,
        cache: &mut KvCache,
        ws: &mut Workspace,
        output_weight: &Tensor,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        let config = &self.config;
        if token >= config.n_vocab {
            return Err(ModelError::TokenOutOfRange {
                token: token as u32,
                vocab: config.n_vocab,
            });
        }
        let position = cache.len();
        if position >= cache.capacity() {
            return Err(ModelError::ContextLengthExceeded {
                capacity: cache.capacity(),
            });
        }

        let head_dim = config.head_dim;
        let q_dims = [config.n_heads, head_dim];
        let kv_dims = [config.n_kv_heads, head_dim];
        let q_len = config.n_heads * head_dim;
        let kv_len = config.n_kv_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        backend.embedding(&self.weights.token_embd, token, &mut ws.x)?;

        for (index, layer) in self.weights.layers.iter().enumerate() {
            backend.rms_norm(&ws.x, &layer.attn_norm, config.rms_epsilon, &mut ws.norm)?;
            backend.mat_vec_group(
                &ws.norm,
                &mut [
                    (&layer.attn_q, &mut ws.q),
                    (&layer.attn_k, &mut ws.k),
                    (&layer.attn_v, &mut ws.v),
                ],
            )?;
            if let Some(bias) = &layer.attn_q_bias {
                backend.add_bias_in_place(&mut ws.q, bias)?;
            }
            if let Some(bias) = &layer.attn_k_bias {
                backend.add_bias_in_place(&mut ws.k, bias)?;
            }
            if let Some(bias) = &layer.attn_v_bias {
                backend.add_bias_in_place(&mut ws.v, bias)?;
            }

            ws.q.reshape(Shape::new(q_dims.to_vec()))?;
            ws.k.reshape(Shape::new(kv_dims.to_vec()))?;
            backend.rope(
                &mut ws.q,
                RopeParams {
                    position,
                    n_heads: config.n_heads,
                    head_dim,
                    rope_dim: config.rope_dim,
                    freq_base: config.rope_theta,
                    rope_type: config.rope_type(),
                },
            )?;
            backend.rope(
                &mut ws.k,
                RopeParams {
                    position,
                    n_heads: config.n_kv_heads,
                    head_dim,
                    rope_dim: config.rope_dim,
                    freq_base: config.rope_theta,
                    rope_type: config.rope_type(),
                },
            )?;
            cache.write(index, position, &ws.k, &ws.v)?;

            ws.attn_out.reshape(Shape::new(q_dims.to_vec()))?;
            let layer_keys = cache.keys(index);
            let layer_values = cache.values(index);
            backend.attention(
                &ws.q,
                &layer_keys,
                &layer_values,
                position + 1,
                scale,
                &mut ws.attn_out,
            )?;

            // Volta as ativações para a visão 1D usada por mat_vec.
            ws.q.reshape(Shape::new(vec![q_len]))?;
            ws.k.reshape(Shape::new(vec![kv_len]))?;
            ws.attn_out.reshape(Shape::new(vec![q_len]))?;

            backend.mat_vec(&layer.attn_output, &ws.attn_out, &mut ws.projected)?;
            backend.add(&ws.x, &ws.projected, &mut ws.norm)?;
            std::mem::swap(&mut ws.x, &mut ws.norm);

            backend.rms_norm(&ws.x, &layer.ffn_norm, config.rms_epsilon, &mut ws.norm)?;
            backend.mat_vec_group(
                &ws.norm,
                &mut [(&layer.ffn_gate, &mut ws.gate), (&layer.ffn_up, &mut ws.up)],
            )?;
            backend.swiglu(&ws.gate, &ws.up, &mut ws.ffn)?;
            backend.mat_vec(&layer.ffn_down, &ws.ffn, &mut ws.projected)?;
            backend.add(&ws.x, &ws.projected, &mut ws.norm)?;
            std::mem::swap(&mut ws.x, &mut ws.norm);
        }

        backend.rms_norm(
            &ws.x,
            &self.weights.output_norm,
            config.rms_epsilon,
            &mut ws.norm,
        )?;
        backend.mat_vec(output_weight, &ws.norm, logits)?;
        cache.advance()?;
        Ok(())
    }
}
