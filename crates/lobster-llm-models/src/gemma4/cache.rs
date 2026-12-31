//! Cache causal do Gemma 4 com reutilização de camadas KV.
//!
//! Cada camada que produz KV (`kv_source == índice`) guarda dois tensores
//! `[n_kv, capacity, head_dim]` em F32; camadas que compartilham KV reutilizam
//! os tensores da camada de origem. O layout é o mesmo do contrato de atenção
//! do backend, então a atenção do Gemma 4 usa o kernel AVX2/paralelo sem
//! copiar o cache.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};

use lobster_core_tensor::{Shape, Tensor};

use crate::ModelError;
use crate::kv_cache::{KvCacheDtype, read_tensor_valid, write_row};

use super::model::TokenScratch;
use super::{Gemma4Config, LayerConfig};

/// Identificador único de cada cache, usado por backends residentes.
///
/// Começa acima dos identificadores do `KvCache` do Llama para que caches de
/// modelos diferentes nunca colidam no mapa de buffers persistentes.
static NEXT_GEMMA4_CACHE_ID: AtomicU64 = AtomicU64::new(1 << 32);

/// Tensores de chave e valor de uma camada que produz KV.
struct LayerCache {
    keys: Tensor,
    values: Tensor,
}

/// Cache de uma sequência Gemma 4.
pub struct Gemma4Cache {
    layers: Vec<Option<LayerCache>>,
    len: usize,
    /// Maior posição já escrita + 1; limita a desquantização na leitura
    /// (a escrita do lote corrente precede a atenção, antes do commit).
    written: usize,
    capacity: usize,
    dimensions: Vec<LayerConfig>,
    heads: (usize, usize),
    keys_dtype: KvCacheDtype,
    values_dtype: KvCacheDtype,
    device_id: u64,
    scratch: Option<TokenScratch>,
}

impl Gemma4Cache {
    // Só camadas com KV próprio recebem tensores; as demais apontam para a origem.
    pub(super) fn new(config: &Gemma4Config, capacity: usize) -> Result<Self, ModelError> {
        Self::new_with_dtypes(config, capacity, KvCacheDtype::F32, KvCacheDtype::F32)
    }

    // Como `new`, com tipos de armazenamento independentes para K e V.
    pub(super) fn new_with_dtypes(
        config: &Gemma4Config,
        capacity: usize,
        keys_dtype: KvCacheDtype,
        values_dtype: KvCacheDtype,
    ) -> Result<Self, ModelError> {
        if capacity == 0 {
            return Err(ModelError::InvalidConfig("capacidade KV deve ser positiva"));
        }
        for layer in &config.layers {
            keys_dtype.validate_head_dim(layer.head_dim)?;
            values_dtype.validate_head_dim(layer.head_dim)?;
        }
        let n_kv = config.summary.n_kv_heads;
        let mut layers = Vec::with_capacity(config.layers.len());
        for (index, layer) in config.layers.iter().enumerate() {
            if layer.kv_source == index {
                let shape = Shape::new(vec![n_kv, capacity, layer.head_dim]);
                layers.push(Some(LayerCache {
                    keys: keys_dtype.alloc_zeros(shape.clone())?,
                    values: values_dtype.alloc_zeros(shape)?,
                }));
            } else {
                layers.push(None);
            }
        }
        Ok(Self {
            layers,
            len: 0,
            written: 0,
            capacity,
            dimensions: config.layers.clone(),
            heads: (config.summary.n_heads, config.summary.n_kv_heads),
            keys_dtype,
            values_dtype,
            device_id: NEXT_GEMMA4_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            scratch: None,
        })
    }

    /// Identificador estável deste cache para backends residentes.
    #[must_use]
    pub fn device_id(&self) -> u64 {
        self.device_id
    }

    /// Tensor de chaves da camada `source` como armazenado (quantizado ou F32).
    ///
    /// Para o attach de dispositivo: buffers existentes reutilizam sem ler o
    /// host; na primeira criação o upload desquantiza para F32.
    pub(crate) fn keys_storage(&self, source: usize) -> &Tensor {
        &self
            .layers
            .get(source)
            .and_then(Option::as_ref)
            .expect("camada KV sem chaves")
            .keys
    }

    /// Tensor de valores da camada `source` como armazenado; ver
    /// [`keys_storage`](Self::keys_storage).
    pub(crate) fn values_storage(&self, source: usize) -> &Tensor {
        &self
            .layers
            .get(source)
            .and_then(Option::as_ref)
            .expect("camada KV sem valores")
            .values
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
        self.written = 0;
    }

    /// Encurta o cache para as `len` primeiras posições.
    ///
    /// O prefixo K/V `0..len` continua válido, inclusive nas camadas que
    /// compartilham KV; as posições seguintes ficam inertes e serão
    /// sobrescritas pelas próximas escritas.
    ///
    /// # Errors
    ///
    /// Retorna erro se `len` exceder a capacidade do cache.
    pub fn truncate(&mut self, len: usize) -> Result<(), ModelError> {
        if len > self.capacity {
            return Err(ModelError::InvalidConfig(
                "truncamento do cache KV além da capacidade",
            ));
        }
        self.len = len;
        self.written = self.written.max(len);
        Ok(())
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
    ///
    /// F32 por empréstimo; quantizado, cópia desquantizada em F32.
    pub(super) fn keys(&self, source: usize) -> Result<Cow<'_, Tensor>, ModelError> {
        let layer = self
            .layers
            .get(source)
            .and_then(Option::as_ref)
            .ok_or(ModelError::InvalidConfig("camada KV sem chaves"))?;
        Ok(read_tensor_valid(
            &layer.keys,
            self.keys_dtype,
            self.written.max(self.len),
        ))
    }

    /// Valores da camada `source` (que produz KV), forma `[n_kv, capacity, head_dim]`.
    pub(super) fn values(&self, source: usize) -> Result<Cow<'_, Tensor>, ModelError> {
        let layer = self
            .layers
            .get(source)
            .and_then(Option::as_ref)
            .ok_or(ModelError::InvalidConfig("camada KV sem valores"))?;
        Ok(read_tensor_valid(
            &layer.values,
            self.values_dtype,
            self.written.max(self.len),
        ))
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
        self.written = self.written.max(position + 1);
        let capacity = self.capacity;
        for head in 0..n_kv {
            let source = head * head_dim..(head + 1) * head_dim;
            let base = (head * capacity + position) * head_dim;
            // Borrows sequenciais por tensor (chaves, depois valores).
            let keys_dtype = self.keys_dtype;
            let values_dtype = self.values_dtype;
            let entry = self.layers.get_mut(layer).and_then(Option::as_mut).ok_or(
                ModelError::InvalidConfig("camada KV compartilhada não escreve"),
            )?;
            write_row(&mut entry.keys, keys_dtype, &keys[source.clone()], base)?;
            write_row(&mut entry.values, values_dtype, &values[source], base)?;
        }
        Ok(())
    }
}
