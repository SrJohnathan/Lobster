//! Cache causal do Gemma 4 com reutilização de camadas KV.
//!
//! Cada camada que produz KV (`kv_source == índice`) guarda dois tensores
//! `[n_kv, capacity, head_dim]` em F32; camadas que compartilham KV reutilizam
//! os tensores da camada de origem. O layout é o mesmo do contrato de atenção
//! do backend, então a atenção do Gemma 4 usa o kernel AVX2/paralelo sem
//! copiar o cache.

use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;

use super::model::TokenScratch;
use super::{Gemma4Config, LayerConfig};

/// Tensores de chave e valor de uma camada que produz KV.
struct LayerCache {
    keys: Tensor,
    values: Tensor,
}

/// Cache de uma sequência Gemma 4.
pub struct Gemma4Cache {
    layers: Vec<Option<LayerCache>>,
    len: usize,
    capacity: usize,
    dimensions: Vec<LayerConfig>,
    heads: (usize, usize),
    scratch: Option<TokenScratch>,
}

impl Gemma4Cache {
    // Só camadas com KV próprio recebem tensores; as demais apontam para a origem.
    pub(super) fn new(config: &Gemma4Config, capacity: usize) -> Result<Self, ModelError> {
        if capacity == 0 {
            return Err(ModelError::InvalidConfig("capacidade KV deve ser positiva"));
        }
        let n_kv = config.summary.n_kv_heads;
        let mut layers = Vec::with_capacity(config.layers.len());
        for (index, layer) in config.layers.iter().enumerate() {
            if layer.kv_source == index {
                let shape = Shape::new(vec![n_kv, capacity, layer.head_dim]);
                layers.push(Some(LayerCache {
                    keys: Tensor::zeros_f32(shape.clone())?,
                    values: Tensor::zeros_f32(shape)?,
                }));
            } else {
                layers.push(None);
            }
        }
        Ok(Self {
            layers,
            len: 0,
            capacity,
            dimensions: config.layers.clone(),
            heads: (config.summary.n_heads, config.summary.n_kv_heads),
            scratch: None,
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

    // Confirma um lote de tokens após todos os blocos terminarem.
    pub(super) fn commit_batch(&mut self, tokens: usize) {
        self.len += tokens;
    }

    // Desfaz escritas parciais se alguma operação falhar: `len` não avançou,
    // então posições além de `len` ficam inertes e serão sobrescritas.
    pub(super) fn rollback(&mut self) {}

    // Retira o workspace do token para reutilização durante o forward.
    pub(super) fn take_scratch(&mut self) -> TokenScratch {
        self.scratch.take().unwrap_or_default()
    }

    // Devolve o workspace ao cache após o forward.
    pub(super) fn put_scratch(&mut self, scratch: TokenScratch) {
        self.scratch = Some(scratch);
    }

    /// Chaves da camada `source` (que produz KV), forma `[n_kv, capacity, head_dim]`.
    pub(super) fn keys(&self, source: usize) -> Result<&Tensor, ModelError> {
        self.layers
            .get(source)
            .and_then(Option::as_ref)
            .map(|layer| &layer.keys)
            .ok_or(ModelError::InvalidConfig("camada KV sem chaves"))
    }

    /// Valores da camada `source` (que produz KV), forma `[n_kv, capacity, head_dim]`.
    pub(super) fn values(&self, source: usize) -> Result<&Tensor, ModelError> {
        self.layers
            .get(source)
            .and_then(Option::as_ref)
            .map(|layer| &layer.values)
            .ok_or(ModelError::InvalidConfig("camada KV sem valores"))
    }

    /// Escreve as chaves e valores de um token na posição `position`.
    ///
    /// `keys` e `values` têm `n_kv * head_dim` valores (cabeças KV contíguas);
    /// cada cabeça é copiada para o seu bloco `[capacity, head_dim]`.
    pub(super) fn write(
        &mut self,
        layer: usize,
        position: usize,
        keys: &[f32],
        values: &[f32],
        n_kv: usize,
        head_dim: usize,
    ) -> Result<(), ModelError> {
        if position >= self.capacity {
            return Err(ModelError::InvalidConfig("posição KV fora da capacidade"));
        }
        let capacity = self.capacity;
        let entry = self.layers.get_mut(layer).and_then(Option::as_mut).ok_or(
            ModelError::InvalidConfig("camada KV compartilhada não escreve"),
        )?;
        let key_data = entry
            .keys
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser F32"))?;
        let value_data = entry
            .values
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser F32"))?;
        for head in 0..n_kv {
            let source = head * head_dim..(head + 1) * head_dim;
            let base = (head * capacity + position) * head_dim;
            key_data[base..base + head_dim].copy_from_slice(&keys[source.clone()]);
            value_data[base..base + head_dim].copy_from_slice(&values[source]);
        }
        Ok(())
    }
}
