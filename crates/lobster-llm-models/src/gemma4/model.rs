//! Caminho de referência do transformer denso Gemma 4.

use lobster_core_backend::Backend;
use lobster_core_tensor::Tensor;
use lobster_llm_gguf::GgufFile;

use crate::{
    ModelError,
    weights::{load_bf16_compact, load_f32_compact, load_tensor},
};

use super::{Gemma4Cache, Gemma4Config, math, mtp::Gemma4Assistant, per_layer::TokenTable};

pub(super) mod batch;
pub(super) mod batch_scratch;
pub(super) mod forward;
pub(super) mod mtp;
pub(super) mod norms;
pub(super) mod scratch;

pub(super) use scratch::{LinearWorkspace, TokenScratch};

use norms::ModelNorms;

pub struct Layer {
    pub norm: Vec<f32>,
    pub q: Tensor,
    pub k: Option<Tensor>,
    pub v: Option<Tensor>,
    pub q_norm: Vec<f32>,
    pub k_norm: Option<Vec<f32>>,
    pub attention_out: Tensor,
    pub attention_post: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
    pub ffn_post: Vec<f32>,
    pub input_gate: Tensor,
    pub projection: Tensor,
    pub post_norm: Vec<f32>,
    pub scale: f32,
}

/// Modelo Gemma 4 denso, com execução causal de referência.
pub struct Gemma4Model {
    pub(super) config: Gemma4Config,
    pub(super) embedding: Tensor,
    pub(super) output: Option<Tensor>,
    pub(super) output_norm: Vec<f32>,
    pub(super) per_token: TokenTable,
    pub(super) per_projection: Tensor,
    pub(super) per_norm: Vec<f32>,
    pub(super) rope_local: Vec<f32>,
    pub(super) rope_global: Vec<f32>,
    pub(super) layers: Vec<Layer>,
    pub(super) assistant: Option<Gemma4Assistant>,
    /// Tensores das normas usados pelo plano residente.
    pub(super) norms: ModelNorms,
    /// Tokens por lote de prefill (micro-lote físico, `-ub`); inicializado
    /// de `LOBSTER_PREFILL_CHUNK` ou do padrão, reconfigurável via setter.
    prefill_chunk: usize,
}

impl std::fmt::Debug for Gemma4Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4Model")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Gemma4Model {
    /// Carrega os pesos densos e quantizados do Gemma 4 de um GGUF.
    ///
    /// Retorna erro para tensores ausentes, dimensões incompatíveis ou tipos não suportados.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, ModelError> {
        let config = Gemma4Config::from_gguf(gguf)?;
        if gguf.tensor("blk.0.ffn_gate_inp.weight").is_some() {
            return Err(ModelError::InvalidConfig("Gemma 4 MoE ainda não suportado"));
        }
        let s = &config.summary;
        let ple_width = config
            .per_layer
            .checked_mul(s.n_layers)
            .ok_or(ModelError::InvalidConfig("dimensão PLE excede usize"))?;
        let embedding = load_tensor(gguf, "token_embd.weight", &[s.n_vocab, s.n_embd])?;
        let output = if gguf.tensor("output.weight").is_some() {
            Some(load_tensor(gguf, "output.weight", &[s.n_vocab, s.n_embd])?)
        } else {
            None
        };
        let output_norm = load_tensor(gguf, "output_norm.weight", &[s.n_embd])?.to_f32();
        let per_token = TokenTable::load(gguf, s.n_vocab, ple_width)?;
        let per_projection =
            load_bf16_compact(gguf, "per_layer_model_proj.weight", &[ple_width, s.n_embd])?;
        let per_norm =
            load_tensor(gguf, "per_layer_proj_norm.weight", &[config.per_layer])?.to_f32();
        let rope_factors = if gguf.tensor("rope_freqs.weight").is_some() {
            let factors = load_tensor(gguf, "rope_freqs.weight", &[s.head_dim / 2])?.to_f32();
            if factors.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(ModelError::InvalidConfig("fatores RoPE inválidos"));
            }
            factors
        } else {
            vec![1.0; s.head_dim / 2]
        };
        // Tabelas de frequência por tipo de camada (local/global), calculadas
        // uma vez; o forward só avalia posição × frequência e sin/cos.
        let local_dim = config
            .layers
            .iter()
            .find(|layer| layer.local)
            .map(|layer| layer.head_dim);
        let global_dim = config
            .layers
            .iter()
            .find(|layer| !layer.local)
            .map(|layer| layer.head_dim);
        let rope_local = local_dim
            .map(|dim| math::rope_frequencies(config.local_theta, dim, None))
            .unwrap_or_default();
        let rope_global = global_dim
            .map(|dim| math::rope_frequencies(s.rope_theta, dim, Some(&rope_factors[..dim / 2])))
            .unwrap_or_default();
        let mut layers = Vec::with_capacity(s.n_layers);
        for (i, c) in config.layers.iter().enumerate() {
            let q_dim = s
                .n_heads
                .checked_mul(c.head_dim)
                .ok_or(ModelError::InvalidConfig("dimensão Q excede usize"))?;
            let kv_dim = s
                .n_kv_heads
                .checked_mul(c.head_dim)
                .ok_or(ModelError::InvalidConfig("dimensão KV excede usize"))?;
            let load = |name: &str, shape: &[usize]| {
                load_tensor(gguf, &format!("blk.{i}.{name}.weight"), shape)
            };
            // PLE gate/projection são F32 no GGUF mas valores BF16; compacta
            // em F16 quando exato para metade do tráfego de decode.
            let load_compact = |name: &str, shape: &[usize]| {
                load_f32_compact(gguf, &format!("blk.{i}.{name}.weight"), shape)
            };
            let own_kv = c.kv_source == i;
            let k = if own_kv {
                Some(load("attn_k", &[kv_dim, s.n_embd])?)
            } else {
                None
            };
            let v = if own_kv && gguf.tensor(&format!("blk.{i}.attn_v.weight")).is_some() {
                Some(load("attn_v", &[kv_dim, s.n_embd])?)
            } else {
                None
            };
            let k_norm = if own_kv {
                Some(load("attn_k_norm", &[c.head_dim])?.to_f32())
            } else {
                None
            };
            let scale = if gguf
                .tensor(&format!("blk.{i}.layer_output_scale.weight"))
                .is_some()
            {
                load("layer_output_scale", &[1])?.to_f32()[0]
            } else {
                1.0
            };
            layers.push(Layer {
                norm: load("attn_norm", &[s.n_embd])?.to_f32(),
                q: load("attn_q", &[q_dim, s.n_embd])?,
                k,
                v,
                k_norm,
                q_norm: load("attn_q_norm", &[c.head_dim])?.to_f32(),
                attention_out: load("attn_output", &[s.n_embd, q_dim])?,
                attention_post: load("post_attention_norm", &[s.n_embd])?.to_f32(),
                ffn_norm: load("ffn_norm", &[s.n_embd])?.to_f32(),
                gate: load("ffn_gate", &[c.ffn, s.n_embd])?,
                up: load("ffn_up", &[c.ffn, s.n_embd])?,
                down: load("ffn_down", &[s.n_embd, c.ffn])?,
                ffn_post: load("post_ffw_norm", &[s.n_embd])?.to_f32(),
                input_gate: load_compact("inp_gate", &[config.per_layer, s.n_embd])?,
                projection: load_compact("proj", &[s.n_embd, config.per_layer])?,
                post_norm: load("post_norm", &[s.n_embd])?.to_f32(),
                scale,
            });
        }
        let head_dims: Vec<usize> = config.layers.iter().map(|layer| layer.head_dim).collect();
        let norms = ModelNorms::new(&layers, &head_dims, &output_norm, &per_norm)?;
        Ok(Self {
            config,
            embedding,
            output,
            output_norm,
            per_token,
            per_projection,
            per_norm,
            rope_local,
            rope_global,
            layers,
            norms,
            assistant: None,
            prefill_chunk: batch::prefill_chunk(),
        })
    }

    /// Configuração global e por camada do modelo.
    #[must_use]
    pub fn config(&self) -> &Gemma4Config {
        &self.config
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

    /// Cria um cache vazio para até `capacity` tokens.
    pub fn new_cache(&self, capacity: usize) -> Result<Gemma4Cache, ModelError> {
        Gemma4Cache::new(&self.config, capacity)
    }

    /// Cria um cache com tipos de armazenamento independentes para K e V.
    ///
    /// # Errors
    ///
    /// Retorna erro se a capacidade for zero ou se um formato quantizado
    /// não couber no `head_dim` de alguma camada.
    pub fn new_cache_with_dtypes(
        &self,
        capacity: usize,
        keys_dtype: crate::KvCacheDtype,
        values_dtype: crate::KvCacheDtype,
    ) -> Result<Gemma4Cache, ModelError> {
        Gemma4Cache::new_with_dtypes(&self.config, capacity, keys_dtype, values_dtype)
    }

    /// Pré-carrega todos os pesos no backend, quando suportado.
    ///
    /// Inclui os tensores lineares consumidos por `mat_vec` para que o backend
    /// CPU possa preparar repacks na carga em vez de no primeiro prompt.
    ///
    /// # Errors
    ///
    /// Retorna erro de backend ao alocar ou preparar os pesos.
    pub fn preload_weights(&self, backend: &dyn Backend) -> Result<(), ModelError> {
        let mut weights: Vec<&Tensor> = Vec::new();
        weights.push(&self.embedding);
        if let Some(output) = &self.output {
            weights.push(output);
        }
        weights.push(&self.per_projection);
        for layer in &self.layers {
            weights.push(&layer.q);
            if let Some(k) = &layer.k {
                weights.push(k);
            }
            if let Some(v) = &layer.v {
                weights.push(v);
            }
            weights.push(&layer.attention_out);
            weights.push(&layer.gate);
            weights.push(&layer.up);
            weights.push(&layer.down);
            weights.push(&layer.input_gate);
            weights.push(&layer.projection);
        }
        // Normas 1-D do plano residente: pequenas, mas resolvidas pelo cache
        // de pesos; pré-carregá-las evita misses e evicções no decode.
        weights.extend(self.norms.all_tensors());
        backend.preload_weights(&weights)?;
        // Apenas tensores consumidos por mat_vec/mat_mul entram no repack.
        let mut linear: Vec<&Tensor> = Vec::with_capacity(self.layers.len() * 9 + 2);
        linear.push(self.output.as_ref().unwrap_or(&self.embedding));
        linear.push(&self.per_projection);
        for layer in &self.layers {
            linear.push(&layer.q);
            if let Some(k) = &layer.k {
                linear.push(k);
            }
            if let Some(v) = &layer.v {
                linear.push(v);
            }
            linear.push(&layer.attention_out);
            linear.push(&layer.gate);
            linear.push(&layer.up);
            linear.push(&layer.down);
            linear.push(&layer.input_gate);
            linear.push(&layer.projection);
        }
        backend.preload_linear_weights(&linear)?;
        if let Some(assistant) = &self.assistant {
            assistant.preload(backend)?;
        }
        Ok(())
    }

    /// Processa tokens causalmente e grava os logits do último token.
    ///
    /// Retorna erro para tokens, cache ou forma de saída incompatíveis.
    pub fn forward(
        &self,
        backend: &dyn Backend,
        tokens: &[u32],
        cache: &mut Gemma4Cache,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::EmptyPrompt);
        }
        if !cache.matches(&self.config) {
            return Err(ModelError::CacheMismatch);
        }
        if logits.shape().dims() != [self.config.summary.n_vocab] || logits.as_f32().is_none() {
            return Err(ModelError::InvalidConfig(
                "logits Gemma 4 devem ser F32 [vocabulário]",
            ));
        }
        if tokens.len() > cache.capacity() - cache.len() {
            return Err(ModelError::ContextLengthExceeded {
                capacity: cache.capacity(),
            });
        }
        for &token in tokens {
            if token as usize >= self.config.summary.n_vocab {
                return Err(ModelError::TokenOutOfRange {
                    token,
                    vocab: self.config.summary.n_vocab,
                });
            }
        }
        // O plano residente atende token e lote. Quando o backend não oferece
        // plano (CPU/WGPU), `forward_plan` devolve `false` antes de tocar o
        // cache e o caminho de referência abaixo assume.
        let mut planned = 0usize;
        while planned < tokens.len() {
            let end = (planned + self.prefill_chunk).min(tokens.len());
            let chunk = &tokens[planned..end];
            let output = (end == tokens.len()).then_some(&mut *logits);
            let done = match output {
                Some(out) => {
                    super::device_forward::forward_plan(self, backend, chunk, cache, Some(out))?
                }
                None => super::device_forward::forward_plan(self, backend, chunk, cache, None)?,
            };
            if !done {
                break;
            }
            planned = end;
        }
        if planned == tokens.len() {
            return Ok(());
        }
        if tokens.len() == 1 {
            if let Err(err) = self.forward_token(backend, tokens[0] as usize, cache, Some(logits)) {
                cache.rollback();
                return Err(err);
            }
            return Ok(());
        }
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.prefill_chunk).min(tokens.len());
            let chunk = &tokens[offset..end];
            let output = (end == tokens.len()).then_some(&mut *logits);
            if let Err(err) = self.forward_batch(backend, chunk, cache, output) {
                cache.rollback();
                return Err(err);
            }
            offset = end;
        }
        Ok(())
    }

    /// Processa embeddings de mídia sem aplicar a escala dos tokens de texto.
    ///
    /// Retorna erro para dimensões ou capacidade incompatíveis.
    pub fn forward_embeddings(
        &self,
        backend: &dyn Backend,
        embeddings: &Tensor,
        cache: &mut Gemma4Cache,
        logits: &mut Tensor,
    ) -> Result<(), ModelError> {
        let dims = embeddings.shape().dims();
        if dims.len() != 2
            || dims[0] == 0
            || dims[1] != self.config.summary.n_embd
            || logits.shape().dims() != [self.config.summary.n_vocab]
            || logits.as_f32().is_none()
            || !cache.matches(&self.config)
        {
            return Err(ModelError::InvalidConfig(
                "embeddings ou cache Gemma 4 incompatíveis",
            ));
        }
        let values = embeddings
            .as_f32()
            .ok_or(ModelError::InvalidConfig("embeddings devem ser F32"))?;
        if dims[0] > cache.capacity() - cache.len() {
            return Err(ModelError::ContextLengthExceeded {
                capacity: cache.capacity(),
            });
        }
        for (index, row) in values.chunks_exact(dims[1]).enumerate() {
            let output = (index + 1 == dims[0]).then_some(&mut *logits);
            // O grafo de referência usa o token de padding 0 na tabela PLE para mídia.
            if let Err(err) = self.forward_input(backend, 0, row, cache, output) {
                cache.rollback();
                return Err(err);
            }
        }
        Ok(())
    }
}
