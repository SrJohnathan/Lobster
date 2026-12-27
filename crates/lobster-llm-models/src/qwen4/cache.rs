//! Cache híbrido do Qwen4: KV/indexador nas camadas QSA e estado recorrente
//! nas camadas lineares.
//!
//! Camadas de atenção completa (`!recurrent`) guardam K/V em F32
//! `[n_kv, capacity, head_dim]` e as chaves cruas/agrupadas do indexador QSA;
//! camadas lineares guardam o histórico da conv e o estado delta net.

use crate::error::ModelError;

use super::config::Qwen4Config;
use super::delta_cache::DeltaCache;
use super::ple_cache::PleCache;
use super::qsa_cache::QsaCache;

/// Cache de uma sequência Qwen4.
///
/// `len` é a quantidade de tokens já processados; cada camada QSA escreve na
/// posição `len` e o chamador avança o cache uma vez após o token inteiro.
pub struct Qwen4Cache {
    len: usize,
    capacity: usize,
    n_kv_heads: usize,
    head_dim: usize,
    indexer_dim: usize,
    kpool: usize,
    layers: Vec<Option<QsaCache>>,
    /// Dimensões esperadas das camadas lineares `(kernel, canais, n_v, head_dim)`.
    ssm: (usize, usize, usize, usize),
    deltas: Vec<Option<DeltaCache>>,
    /// Dimensões esperadas do PLE `(kernel, dilação, canais)`, quando existe.
    ple: (usize, usize, usize),
    /// Camada que aplica o PLE, quando o modelo a declara.
    ple_layer: Option<usize>,
    /// Histórico da camada PLE (só existe quando o modelo declara a camada).
    ple_cache: Option<PleCache>,
}

impl std::fmt::Debug for Qwen4Cache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Cache")
            .field("len", &self.len)
            .field("capacity", &self.capacity)
            .field(
                "qsa_layers",
                &self.layers.iter().filter(|l| l.is_some()).count(),
            )
            .field(
                "delta_layers",
                &self.deltas.iter().filter(|l| l.is_some()).count(),
            )
            .finish()
    }
}

impl Qwen4Cache {
    /// Aloca o cache com a capacidade informada (posições).
    ///
    /// Camadas não recorrentes do tronco recebem cache QSA (K/V e indexador);
    /// as lineares recebem histórico da conv e estado delta net zerados.
    /// Erros: capacidade zero, dimensões inválidas ou alocação falha.
    pub fn new(config: &Qwen4Config, capacity: usize) -> Result<Self, ModelError> {
        if capacity == 0 {
            return Err(ModelError::InvalidConfig(
                "capacidade do cache deve ser maior que zero",
            ));
        }
        if config.n_kv_heads == 0
            || config.head_dim == 0
            || config.indexer_key_length == 0
            || config.compress_ratio <= 1
        {
            return Err(ModelError::InvalidConfig("dimensões do cache inválidas"));
        }
        let ssm = &config.ssm;
        let key_dim =
            ssm.state_size
                .checked_mul(ssm.group_count)
                .ok_or(ModelError::InvalidConfig(
                    "dimensão do cache delta net excede usize",
                ))?;
        let value_dim =
            ssm.state_size
                .checked_mul(ssm.time_step_rank)
                .ok_or(ModelError::InvalidConfig(
                    "dimensão do cache delta net excede usize",
                ))?;
        let channels = key_dim
            .checked_mul(2)
            .and_then(|size| size.checked_add(value_dim))
            .ok_or(ModelError::InvalidConfig(
                "dimensão do cache delta net excede usize",
            ))?;
        let hc_dim =
            config
                .hc_count
                .checked_mul(config.n_embd)
                .ok_or(ModelError::InvalidConfig(
                    "dimensão do cache PLE excede usize",
                ))?;
        let (ple, ple_cache) = match &config.ple {
            Some(ple) => (
                (ple.conv_kernel, ple.ngram_size, hc_dim),
                Some(PleCache::new(ple.conv_kernel, ple.ngram_size, hc_dim)?),
            ),
            None => ((0, 0, 0), None),
        };
        let mut layers = Vec::with_capacity(config.n_layers);
        let mut deltas = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            if config.is_recurrent(layer) {
                layers.push(None);
                deltas.push(Some(DeltaCache::new(
                    ssm.conv_kernel,
                    channels,
                    ssm.time_step_rank,
                    ssm.state_size,
                )?));
            } else {
                layers.push(Some(QsaCache::new(
                    config.n_kv_heads,
                    config.head_dim,
                    config.indexer_key_length,
                    config.compress_ratio,
                    capacity,
                )?));
                deltas.push(None);
            }
        }
        Ok(Self {
            len: 0,
            capacity,
            n_kv_heads: config.n_kv_heads,
            head_dim: config.head_dim,
            indexer_dim: config.indexer_key_length,
            kpool: config.compress_ratio,
            layers,
            ssm: (
                ssm.conv_kernel,
                channels,
                ssm.time_step_rank,
                ssm.state_size,
            ),
            deltas,
            ple,
            ple_layer: config.ple.as_ref().map(|ple| ple.layer),
            ple_cache,
        })
    }

    /// Quantidade de tokens já processados.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Indica se o cache está vazio.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Capacidade máxima de posições.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Descarta a sequência atual: zera `len`, o estado recorrente e o
    /// histórico das camadas lineares; posições KV acima de `len` são
    /// ignoradas porque a próxima sequência as sobrescreve.
    pub fn reset(&mut self) {
        self.len = 0;
        for delta in self.deltas.iter_mut().flatten() {
            delta.clear();
        }
        if let Some(ple) = self.ple_cache.as_mut() {
            ple.clear();
        }
    }

    /// Avança uma posição após processar um token inteiro.
    ///
    /// # Errors
    ///
    /// Retorna [`ModelError::ContextLengthExceeded`] se a capacidade acabou.
    pub fn advance(&mut self) -> Result<(), ModelError> {
        self.advance_by(1)
    }

    /// Avança `tokens` posições após processar um lote de tokens inteiro.
    ///
    /// # Errors
    ///
    /// Retorna [`ModelError::ContextLengthExceeded`] se a capacidade for
    /// insuficiente; nesse caso `len` não muda.
    pub fn advance_by(&mut self, tokens: usize) -> Result<(), ModelError> {
        let end = self
            .len
            .checked_add(tokens)
            .ok_or(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            })?;
        if end > self.capacity {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        }
        self.len = end;
        Ok(())
    }

    // Posição de escrita do próximo token.
    pub(super) fn position(&self) -> usize {
        self.len
    }

    // Cache da camada QSA informada.
    pub(super) fn qsa_mut(&mut self, layer: usize) -> Result<&mut QsaCache, ModelError> {
        self.layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or(ModelError::InvalidConfig("camada sem cache QSA"))
    }

    // Dimensões globais para conferir contra a camada QSA.
    pub(super) fn dimensions(&self) -> (usize, usize, usize, usize) {
        (self.n_kv_heads, self.head_dim, self.indexer_dim, self.kpool)
    }

    // Dimensões esperadas para as camadas lineares.
    pub(super) fn delta_dimensions(&self) -> (usize, usize, usize, usize) {
        self.ssm
    }

    // Dimensões esperadas para a camada PLE.
    pub(super) fn ple_dimensions(&self) -> (usize, usize, usize) {
        self.ple
    }

    // Cache do histórico PLE; só existe para a camada declarada.
    pub(super) fn ple_mut(&mut self, layer: usize) -> Result<&mut PleCache, ModelError> {
        if self.ple_layer != Some(layer) {
            return Err(ModelError::InvalidConfig("camada sem cache PLE"));
        }
        self.ple_cache
            .as_mut()
            .ok_or(ModelError::InvalidConfig("camada sem cache PLE"))
    }

    // Cache da camada linear informada.
    pub(super) fn delta_mut(&mut self, layer: usize) -> Result<&mut DeltaCache, ModelError> {
        self.deltas
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or(ModelError::InvalidConfig("camada sem cache delta net"))
    }
}
