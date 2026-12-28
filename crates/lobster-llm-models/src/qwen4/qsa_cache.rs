//! Cache de uma camada QSA: KV F32 e chaves cruas/agrupadas do indexador.

use lobster_core_tensor::{DType, F16, Shape, Tensor};

use crate::error::ModelError;

/// Tensores e chaves do indexador de uma camada QSA.
pub(super) struct QsaCache {
    keys: Tensor,
    values: Tensor,
    index_raw: Vec<f32>,
    index_pooled: Vec<f32>,
    n_kv_heads: usize,
    capacity: usize,
    head_dim: usize,
    indexer_dim: usize,
}

impl QsaCache {
    // Aloca KV, chaves cruas e chaves agrupadas (blocos completos).
    pub(super) fn new(
        n_kv_heads: usize,
        head_dim: usize,
        indexer_dim: usize,
        kpool: usize,
        capacity: usize,
    ) -> Result<Self, ModelError> {
        let compact = std::env::var("LOBSTER_QWEN4_KV_F16")
            .map(|value| value != "0" && !value.is_empty())
            .unwrap_or(false);
        Self::new_with_compact(n_kv_heads, head_dim, indexer_dim, kpool, capacity, compact)
    }

    // Aloca o cache KV em F32 ou F16 compacto.
    pub(super) fn new_with_compact(
        n_kv_heads: usize,
        head_dim: usize,
        indexer_dim: usize,
        kpool: usize,
        capacity: usize,
        compact: bool,
    ) -> Result<Self, ModelError> {
        let kv_shape = Shape::new(vec![n_kv_heads, capacity, head_dim]);
        let raw_len = capacity
            .checked_mul(indexer_dim)
            .ok_or(ModelError::InvalidConfig(
                "tamanho das chaves QSA excede usize",
            ))?;
        let max_blocks = capacity.div_ceil(kpool);
        let pooled_len = max_blocks
            .checked_mul(indexer_dim)
            .ok_or(ModelError::InvalidConfig(
                "tamanho das chaves QSA excede usize",
            ))?;
        Ok(Self {
            keys: if compact {
                Tensor::zeros_f16(kv_shape.clone())?
            } else {
                Tensor::zeros_f32(kv_shape.clone())?
            },
            values: if compact {
                Tensor::zeros_f16(kv_shape)?
            } else {
                Tensor::zeros_f32(kv_shape)?
            },
            index_raw: vec![0.0; raw_len],
            index_pooled: vec![0.0; pooled_len],
            n_kv_heads,
            capacity,
            head_dim,
            indexer_dim,
        })
    }

    /// Quantidade de cabeças KV.
    pub(super) fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    /// Capacidade de posições.
    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Dimensão de cada cabeça de atenção.
    pub(super) fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Quantidade máxima de blocos completos.
    pub(super) fn max_blocks(&self) -> usize {
        self.index_pooled.len() / self.indexer_dim
    }

    /// Chaves KV `[n_kv, capacity, head_dim]`.
    pub(super) fn keys(&self) -> &Tensor {
        &self.keys
    }

    /// Valores KV `[n_kv, capacity, head_dim]`.
    pub(super) fn values(&self) -> &Tensor {
        &self.values
    }

    /// Escreve K e V do token na posição `position` (layout `[head, dim]`).
    pub(super) fn write_kv(
        &mut self,
        position: usize,
        keys: &[f32],
        values: &[f32],
    ) -> Result<(), ModelError> {
        let row = self.n_kv_heads * self.head_dim;
        if position >= self.capacity || keys.len() != row || values.len() != row {
            return Err(ModelError::InvalidConfig(
                "escrita KV com posição ou dimensão inválida",
            ));
        }
        let capacity = self.capacity;
        let head_dim = self.head_dim;
        if self.keys.dtype() == DType::F16 {
            let key_data = self
                .keys
                .as_f16_mut()
                .ok_or(ModelError::InvalidConfig("cache KV deve ser F16"))?;
            let value_data = self
                .values
                .as_f16_mut()
                .ok_or(ModelError::InvalidConfig("cache KV deve ser F16"))?;
            for head in 0..self.n_kv_heads {
                let source = head * head_dim..(head + 1) * head_dim;
                let base = (head * capacity + position) * head_dim;
                for (slot, &value) in key_data[base..base + head_dim]
                    .iter_mut()
                    .zip(&keys[source.clone()])
                {
                    *slot = F16::from_f32(value);
                }
                for (slot, &value) in value_data[base..base + head_dim]
                    .iter_mut()
                    .zip(&values[source])
                {
                    *slot = F16::from_f32(value);
                }
            }
            return Ok(());
        }
        let key_data = self
            .keys
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser F32"))?;
        let value_data = self
            .values
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser F32"))?;
        for head in 0..self.n_kv_heads {
            let source = head * head_dim..(head + 1) * head_dim;
            let base = (head * capacity + position) * head_dim;
            key_data[base..base + head_dim].copy_from_slice(&keys[source.clone()]);
            value_data[base..base + head_dim].copy_from_slice(&values[source]);
        }
        Ok(())
    }

    /// Indica se o cache KV está compactado em F16.
    pub(super) fn is_compact(&self) -> bool {
        self.keys.dtype() == DType::F16
    }

    /// Chaves de K do cache como fatia F32.
    pub(super) fn key_data(&self) -> Result<&[f32], ModelError> {
        self.keys
            .as_f32()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser F32"))
    }

    /// Valores de V do cache como fatia F32.
    pub(super) fn value_data(&self) -> Result<&[f32], ModelError> {
        self.values
            .as_f32()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser F32"))
    }

    /// Chaves de K do cache como fatia F16.
    pub(super) fn key_f16_data(&self) -> Result<&[F16], ModelError> {
        self.keys
            .as_f16()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser F16"))
    }

    /// Valores de V do cache como fatia F16.
    pub(super) fn value_f16_data(&self) -> Result<&[F16], ModelError> {
        self.values
            .as_f16()
            .ok_or(ModelError::InvalidConfig("cache KV deve ser F16"))
    }

    /// Guarda a chave crua do indexador de um token.
    pub(super) fn write_raw_key(&mut self, position: usize, key: &[f32]) -> Result<(), ModelError> {
        if position >= self.capacity || key.len() != self.indexer_dim {
            return Err(ModelError::InvalidConfig(
                "chave crua do indexador com posição ou dimensão inválida",
            ));
        }
        let base = position * self.indexer_dim;
        self.index_raw[base..base + self.indexer_dim].copy_from_slice(key);
        Ok(())
    }

    /// Chave crua do indexador na posição `position`.
    pub(super) fn raw_key(&self, position: usize) -> Result<&[f32], ModelError> {
        if position >= self.capacity {
            return Err(ModelError::InvalidConfig(
                "chave crua do indexador fora da capacidade",
            ));
        }
        let base = position * self.indexer_dim;
        Ok(&self.index_raw[base..base + self.indexer_dim])
    }

    /// Guarda a chave agrupada (norma + RoPE já aplicadas) do bloco `block`.
    pub(super) fn write_pooled(&mut self, block: usize, key: &[f32]) -> Result<(), ModelError> {
        if block >= self.max_blocks() || key.len() != self.indexer_dim {
            return Err(ModelError::InvalidConfig(
                "chave agrupada do indexador com bloco ou dimensão inválida",
            ));
        }
        let base = block * self.indexer_dim;
        self.index_pooled[base..base + self.indexer_dim].copy_from_slice(key);
        Ok(())
    }

    /// Chave agrupada do bloco `block`.
    pub(super) fn pooled_key(&self, block: usize) -> Result<&[f32], ModelError> {
        if block >= self.max_blocks() {
            return Err(ModelError::InvalidConfig(
                "chave agrupada do indexador fora da capacidade",
            ));
        }
        let base = block * self.indexer_dim;
        Ok(&self.index_pooled[base..base + self.indexer_dim])
    }
}
