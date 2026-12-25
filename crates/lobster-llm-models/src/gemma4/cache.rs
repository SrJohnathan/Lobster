//! Cache causal do Gemma 4 com reutilização de camadas KV.

use crate::ModelError;

use super::{Gemma4Config, LayerConfig};

pub(super) struct Entry {
    pub(super) keys: Vec<f32>,
    pub(super) values: Vec<f32>,
}

/// Cache de uma sequência Gemma 4.
pub struct Gemma4Cache {
    pub(super) layers: Vec<Vec<Entry>>,
    len: usize,
    capacity: usize,
    dimensions: Vec<LayerConfig>,
    heads: (usize, usize),
}

impl Gemma4Cache {
    // Somente blocos que produzem KV recebem entradas.
    pub(super) fn new(config: &Gemma4Config, capacity: usize) -> Result<Self, ModelError> {
        if capacity == 0 {
            return Err(ModelError::InvalidConfig("capacidade KV deve ser positiva"));
        }
        Ok(Self {
            layers: (0..config.layers.len()).map(|_| Vec::new()).collect(),
            len: 0,
            capacity,
            dimensions: config.layers.clone(),
            heads: (config.summary.n_heads, config.summary.n_kv_heads),
        })
    }

    /// Quantidade de tokens processados.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Indica se a sequência está vazia.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Capacidade máxima da sequência.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Descarta as entradas da sequência atual.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
        self.len = 0;
    }

    // Verifica a geometria antes de reutilizar o cache.
    pub(super) fn matches(&self, config: &Gemma4Config) -> bool {
        self.dimensions == config.layers
            && self.heads == (config.summary.n_heads, config.summary.n_kv_heads)
    }

    // Confirma o token apenas após todos os blocos terminarem.
    pub(super) fn commit(&mut self) {
        self.len += 1;
    }

    // Desfaz escritas parciais se alguma operação falhar.
    pub(super) fn rollback(&mut self) {
        for layer in &mut self.layers {
            layer.truncate(self.len);
        }
    }
}
