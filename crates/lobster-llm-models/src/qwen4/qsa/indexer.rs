//! Indexador QSA: chaves cruas/agrupadas, consulta e seleção de blocos.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

use super::super::config::Qwen4Config;
use super::super::math;
use super::super::qsa_cache::QsaCache;

/// Pesos do indexador de uma camada QSA.
pub(crate) struct IndexerWeights {
    /// `indexer.q_proj`: `[n_heads * dim, n_embd]`.
    pub(crate) q_proj: Tensor,
    /// `indexer.k_proj`: `[dim, n_embd]`.
    pub(crate) k_proj: Tensor,
    /// `indexer.q_norm`: gama `[dim]`.
    pub(crate) q_norm: Vec<f32>,
    /// `indexer.k_norm`: gama `[dim]`.
    pub(crate) k_norm: Vec<f32>,
}

/// Indexador QSA de uma camada: pontua blocos de `compress_ratio` células.
pub(crate) struct Indexer {
    n_heads: usize,
    dim: usize,
    kpool: usize,
    top_blocks: usize,
    rope_dim: usize,
    theta: f32,
    rms_epsilon: f32,
    q_proj: Tensor,
    k_proj: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// As gamas das normas do indexador como tensores F32 `[dim]` para o plano.
    q_norm_tensor: Tensor,
    k_norm_tensor: Tensor,
}

impl Indexer {
    /// Acrescenta as projeções do indexador à lista de pesos lineares
    /// pré-carregados na carga.
    pub(crate) fn push_linear_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        out.push(&self.q_proj);
        out.push(&self.k_proj);
    }

    /// Acrescenta os pesos que o plano Vulkan resolve no indexador: as
    /// projeções e as gamas das normas de consulta e de chave.
    pub(crate) fn push_plan_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        self.push_linear_weights(out);
        out.push(&self.q_norm_tensor);
        out.push(&self.k_norm_tensor);
    }

    /// Quantidade de cabeças da consulta do indexador.
    pub(crate) fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// Quantidade máxima de blocos completos atendidos (`top_k / compress_ratio`).
    pub(crate) fn top_blocks(&self) -> usize {
        self.top_blocks
    }

    /// Dimensão rotacionada pelo RoPE no indexador.
    pub(crate) fn rope_dim(&self) -> usize {
        self.rope_dim
    }

    /// Base do RoPE do indexador.
    pub(crate) fn theta(&self) -> f32 {
        self.theta
    }

    /// Epsilon das normas do indexador.
    pub(crate) fn rms_epsilon(&self) -> f32 {
        self.rms_epsilon
    }

    /// Projeção das consultas `[n_heads * dim, n_embd]`.
    pub(crate) fn q_proj(&self) -> &Tensor {
        &self.q_proj
    }

    /// Projeção das chaves `[dim, n_embd]`.
    pub(crate) fn k_proj(&self) -> &Tensor {
        &self.k_proj
    }

    /// Gama da norma das consultas `[dim]` como tensor F32.
    pub(crate) fn q_norm_tensor(&self) -> &Tensor {
        &self.q_norm_tensor
    }

    /// Gama da norma das chaves `[dim]` como tensor F32.
    pub(crate) fn k_norm_tensor(&self) -> &Tensor {
        &self.k_norm_tensor
    }
}

// Produto matriz-vetor devolvendo o resultado como vetor F32.
fn linear(
    backend: &dyn Backend,
    weight: &Tensor,
    input: &Tensor,
    rows: usize,
) -> Result<Vec<f32>, ModelError> {
    let mut output = Tensor::zeros_f32(Shape::new(vec![rows]))?;
    backend.mat_vec(weight, input, &mut output)?;
    let data = output.as_f32().ok_or(ModelError::InvalidConfig(
        "projeção do indexador deve ser F32",
    ))?;
    Ok(data.to_vec())
}

// Produto escalar entre dois vetores de mesmo tamanho.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Indexer {
    /// Monta e valida o indexador a partir dos pesos e da configuração.
    ///
    /// Erros: formas incompatíveis, normas com valor não finito ou
    /// `compress_ratio`/`top_k` inválidos.
    pub(super) fn new(config: &Qwen4Config, weights: IndexerWeights) -> Result<Self, ModelError> {
        let n_heads = config.indexer_head_count;
        let dim = config.indexer_key_length;
        let kpool = config.compress_ratio;
        if n_heads == 0
            || dim == 0
            || kpool <= 1
            || config.indexer_top_k % kpool != 0
            || config.rope_dim == 0
            || config.rope_dim % 2 != 0
            || config.rope_dim > dim
        {
            return Err(ModelError::InvalidConfig(
                "parâmetros do indexador inválidos",
            ));
        }
        let top_blocks = config.indexer_top_k / kpool;
        if top_blocks == 0 {
            return Err(ModelError::InvalidConfig("top_k do indexador insuficiente"));
        }
        if weights.q_proj.shape().dims() != [n_heads * dim, config.n_embd]
            || weights.k_proj.shape().dims() != [dim, config.n_embd]
            || weights.q_norm.len() != dim
            || weights.k_norm.len() != dim
            || weights
                .q_norm
                .iter()
                .chain(&weights.k_norm)
                .any(|value| !value.is_finite())
        {
            return Err(ModelError::InvalidConfig("pesos do indexador inválidos"));
        }
        let q_norm_tensor = Tensor::from_f32(Shape::new(vec![dim]), weights.q_norm.clone())?;
        let k_norm_tensor = Tensor::from_f32(Shape::new(vec![dim]), weights.k_norm.clone())?;
        Ok(Self {
            n_heads,
            dim,
            kpool,
            top_blocks,
            rope_dim: config.rope_dim,
            theta: config.rope_theta,
            rms_epsilon: config.rms_epsilon,
            q_proj: weights.q_proj,
            k_proj: weights.k_proj,
            q_norm: weights.q_norm,
            k_norm: weights.k_norm,
            q_norm_tensor,
            k_norm_tensor,
        })
    }

    /// Dimensão das chaves (`indexer.key_length`).
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// Tamanho do bloco de compressão (`compress_ratio`).
    pub(crate) fn kpool(&self) -> usize {
        self.kpool
    }

    /// Tamanho da consulta projetada (`n_heads * dim`).
    pub(super) fn query_len(&self) -> usize {
        self.n_heads * self.dim
    }

    /// Grava a chave crua do token e, se o bloco fechar, a chave agrupada.
    ///
    /// A chave agrupada é a média das `kpool` chaves cruas do bloco, seguida
    /// de RMSNorm (`indexer.k_norm`) e RoPE Neox na posição do primeiro membro.
    pub(super) fn write_keys(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        position: usize,
        cache: &mut QsaCache,
    ) -> Result<(), ModelError> {
        let raw = linear(backend, &self.k_proj, input, self.dim)?;
        self.record_key(position, &raw, cache)
    }

    /// Registra a chave crua já projetada do token e fecha o bloco se preciso.
    ///
    /// Usado pelo caminho em lote, que projeta `k_proj` com `mat_mul`; o
    /// efeito no cache é o mesmo de [`Self::write_keys`].
    pub(super) fn record_key(
        &self,
        position: usize,
        raw: &[f32],
        cache: &mut QsaCache,
    ) -> Result<(), ModelError> {
        cache.write_raw_key(position, raw)?;
        if (position + 1) % self.kpool != 0 {
            return Ok(());
        }
        let block = position / self.kpool;
        let first = block * self.kpool;
        let mut pooled = vec![0.0f32; self.dim];
        for member in 0..self.kpool {
            let key = cache.raw_key(first + member)?;
            for (slot, &value) in pooled.iter_mut().zip(&key) {
                *slot += value;
            }
        }
        let inv = 1.0 / self.kpool as f32;
        for value in &mut pooled {
            *value *= inv;
        }
        let mut normed = vec![0.0f32; self.dim];
        math::rms_norm_into(&pooled, &self.k_norm, self.rms_epsilon, &mut normed);
        math::rope_neox(&mut normed, self.dim, self.rope_dim, first, self.theta);
        cache.write_pooled(block, &normed)
    }

    /// Projeta `k_proj` de um lote `[n_tokens, n_embd]` em ordem de linha.
    pub(super) fn project_keys_batch(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        n_tokens: usize,
    ) -> Result<Vec<f32>, ModelError> {
        project_batch(backend, &self.k_proj, input, n_tokens, self.dim)
    }

    /// Projeta `q_proj` de um lote `[n_tokens, n_embd]` em ordem de linha.
    pub(super) fn project_queries_batch(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        n_tokens: usize,
    ) -> Result<Vec<f32>, ModelError> {
        project_batch(
            backend,
            &self.q_proj,
            input,
            n_tokens,
            self.n_heads * self.dim,
        )
    }

    /// Pontua os blocos completos e devolve as células selecionadas.
    ///
    /// Mantém os `top_k / compress_ratio` blocos de maior pontuação (empate
    /// pelo menor índice de bloco) mais a cauda incompleta; a lista de células
    /// sai ordenada e sem repetição. Erros: dimensões ou projeção inválidas.
    pub(super) fn select_cells(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        position: usize,
        cache: &QsaCache,
    ) -> Result<Vec<usize>, ModelError> {
        let mut query = linear(backend, &self.q_proj, input, self.n_heads * self.dim)?;
        self.select_cells_from_query(&mut query, position, cache)
    }

    /// Seleciona células a partir da consulta já projetada.
    ///
    /// Aplica RMSNorm por cabeça e RoPE Neox na posição em `query`
    /// (`[n_heads, dim]`) antes de pontuar os blocos; usado também pelo
    /// caminho em lote.
    pub(super) fn select_cells_from_query(
        &self,
        query: &mut [f32],
        position: usize,
        cache: &QsaCache,
    ) -> Result<Vec<usize>, ModelError> {
        if query.len() != self.n_heads * self.dim {
            return Err(ModelError::InvalidConfig(
                "consulta do indexador com dimensão inválida",
            ));
        }
        math::rms_norm_heads_in_place(query, self.dim, &self.q_norm, self.rms_epsilon);
        for head in query.chunks_exact_mut(self.dim) {
            math::rope_neox(head, self.dim, self.rope_dim, position, self.theta);
        }
        let blocks = (position + 1) / self.kpool;
        if blocks > cache.max_blocks() {
            return Err(ModelError::InvalidConfig(
                "blocos do indexador excedem a capacidade",
            ));
        }
        let scale = 1.0 / (self.dim as f32).sqrt();
        let mut scores = Vec::with_capacity(blocks);
        #[cfg(target_arch = "x86_64")]
        let simd = self.dim % 8 == 0 && super::super::simd::available();
        #[cfg(not(target_arch = "x86_64"))]
        let simd = false;
        let mut pooled = vec![0.0f32; self.dim];
        for block in 0..blocks {
            cache.pooled_key_into(block, &mut pooled)?;
            let score = if simd {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: AVX2/FMA detectados, `dim` múltiplo de 8 e `query`
                // tem `n_heads * dim` valores (validado no início da função).
                unsafe {
                    super::super::simd::indexer_score(query, &pooled, self.n_heads, self.dim, scale)
                }
                #[cfg(not(target_arch = "x86_64"))]
                unreachable!("simd só é verdadeiro em x86_64")
            } else {
                let mut score = 0.0f32;
                for head in 0..self.n_heads {
                    let q = &query[head * self.dim..(head + 1) * self.dim];
                    score += dot(q, &pooled).max(0.0) * scale;
                }
                score
            };
            scores.push(score);
        }
        let mut order: Vec<usize> = (0..blocks).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        let picked = order.len().min(self.top_blocks);
        let mut cells = Vec::with_capacity(picked * self.kpool + self.kpool - 1);
        for &block in &order[..picked] {
            for member in 0..self.kpool {
                cells.push(block * self.kpool + member);
            }
        }
        for tail in blocks * self.kpool..=position {
            cells.push(tail);
        }
        cells.sort_unstable();
        Ok(cells)
    }
}

// Projeta `[rows, n_embd]` sobre um lote `[n_tokens, n_embd]` em ordem de linha.
fn project_batch(
    backend: &dyn Backend,
    weight: &Tensor,
    input: &Tensor,
    n_tokens: usize,
    rows: usize,
) -> Result<Vec<f32>, ModelError> {
    let mut output = Tensor::zeros_f32(Shape::new(vec![n_tokens, rows]))?;
    backend.mat_mul(weight, input, &mut output)?;
    let data = output.as_f32().ok_or(ModelError::InvalidConfig(
        "projeção do indexador deve ser F32",
    ))?;
    Ok(data.to_vec())
}
