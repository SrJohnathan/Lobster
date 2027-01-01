//! Cache de uma camada QSA: KV F32 e chaves cruas/agrupadas do indexador.

use std::borrow::Cow;

use lobster_core_tensor::{DType, F16, Shape, Tensor};

use crate::error::ModelError;
use crate::kv_cache::{KvCacheDtype, read_tensor, write_row};

// Chaves do indexador em F32 ou F16 compacto.
enum IndexStorage {
    F32(Vec<f32>),
    F16(Vec<F16>),
}

impl IndexStorage {
    fn zeros(len: usize, compact: bool) -> Self {
        if compact {
            Self::F16(vec![F16::from_f32(0.0); len])
        } else {
            Self::F32(vec![0.0; len])
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F16(values) => values.len(),
        }
    }

    fn write(&mut self, base: usize, key: &[f32]) {
        match self {
            Self::F32(values) => values[base..base + key.len()].copy_from_slice(key),
            Self::F16(values) => {
                for (slot, &value) in values[base..base + key.len()].iter_mut().zip(key) {
                    *slot = F16::from_f32(value);
                }
            }
        }
    }

    fn read_into(&self, base: usize, out: &mut [f32]) {
        let len = out.len();
        match self {
            Self::F32(values) => out.copy_from_slice(&values[base..base + len]),
            Self::F16(values) => {
                for (slot, &value) in out.iter_mut().zip(&values[base..base + len]) {
                    *slot = value.to_f32();
                }
            }
        }
    }
}

/// Tensores e chaves do indexador de uma camada QSA.
pub(crate) struct QsaCache {
    keys: Tensor,
    values: Tensor,
    index_raw: IndexStorage,
    index_pooled: IndexStorage,
    n_kv_heads: usize,
    capacity: usize,
    head_dim: usize,
    indexer_dim: usize,
    kpool: usize,
    /// Armazenamento quantizado do KV (F32 aqui também cobre o modo F16
    /// compacto, decidido pelo dtype do tensor).
    keys_dtype: KvCacheDtype,
    values_dtype: KvCacheDtype,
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
        let keys = if compact {
            Tensor::zeros_f16(kv_shape.clone())?
        } else {
            Tensor::zeros_f32(kv_shape.clone())?
        };
        let values = if compact {
            Tensor::zeros_f16(kv_shape)?
        } else {
            Tensor::zeros_f32(kv_shape)?
        };
        Self::assemble(
            keys,
            values,
            n_kv_heads,
            head_dim,
            indexer_dim,
            kpool,
            capacity,
            compact,
            KvCacheDtype::F32,
            KvCacheDtype::F32,
        )
    }

    // Aloca KV nos formatos quantizados informados; o indexador segue o
    // modo compacto da variável `LOBSTER_QWEN4_KV_F16`, como em `new`.
    pub(super) fn new_with_dtypes(
        n_kv_heads: usize,
        head_dim: usize,
        indexer_dim: usize,
        kpool: usize,
        capacity: usize,
        keys_dtype: KvCacheDtype,
        values_dtype: KvCacheDtype,
    ) -> Result<Self, ModelError> {
        keys_dtype.validate_head_dim(head_dim)?;
        values_dtype.validate_head_dim(head_dim)?;
        let compact = std::env::var("LOBSTER_QWEN4_KV_F16")
            .map(|value| value != "0" && !value.is_empty())
            .unwrap_or(false);
        let kv_shape = Shape::new(vec![n_kv_heads, capacity, head_dim]);
        Self::assemble(
            keys_dtype.alloc_zeros(kv_shape.clone())?,
            values_dtype.alloc_zeros(kv_shape)?,
            n_kv_heads,
            head_dim,
            indexer_dim,
            kpool,
            capacity,
            compact,
            keys_dtype,
            values_dtype,
        )
    }

    // Monta o cache a partir dos tensores KV já alocados.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        keys: Tensor,
        values: Tensor,
        n_kv_heads: usize,
        head_dim: usize,
        indexer_dim: usize,
        kpool: usize,
        capacity: usize,
        compact_indexer: bool,
        keys_dtype: KvCacheDtype,
        values_dtype: KvCacheDtype,
    ) -> Result<Self, ModelError> {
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
            keys,
            values,
            index_raw: IndexStorage::zeros(raw_len, compact_indexer),
            index_pooled: IndexStorage::zeros(pooled_len, compact_indexer),
            n_kv_heads,
            capacity,
            head_dim,
            indexer_dim,
            kpool,
            keys_dtype,
            values_dtype,
        })
    }

    /// Dimensão da chave do indexador.
    pub(super) fn indexer_dim(&self) -> usize {
        self.indexer_dim
    }

    /// Tamanho do bloco do indexador (`compress_ratio`).
    pub(super) fn kpool(&self) -> usize {
        self.kpool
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

    /// Retorna os tensores K/V no formato de armazenamento do cache, sem desquantizá-los.
    pub(super) fn kv_tensors(&self) -> (&Tensor, &Tensor) {
        (&self.keys, &self.values)
    }

    /// Tensores K/V mutáveis, para o host restaurar o estado lido do dispositivo.
    pub(super) fn kv_tensors_mut(&mut self) -> (&mut Tensor, &mut Tensor) {
        (&mut self.keys, &mut self.values)
    }

    /// Indica se o cache K/V usa o formato q4_0 esperado pelo plano Vulkan.
    pub(super) fn supports_device_q4_0(&self) -> bool {
        self.keys.dtype() == DType::Q4_0 && self.values.dtype() == DType::Q4_0
    }

    /// Todas as chaves cruas do indexador em F32 (`[capacity, indexer_dim]`).
    pub(super) fn raw_values(&self) -> Vec<f32> {
        let mut values = vec![0.0f32; self.index_raw.len()];
        self.index_raw.read_into(0, &mut values);
        values
    }

    /// Todas as chaves agrupadas do indexador em F32 (`[max_blocks, indexer_dim]`).
    pub(super) fn pooled_values(&self) -> Vec<f32> {
        let mut values = vec![0.0f32; self.index_pooled.len()];
        self.index_pooled.read_into(0, &mut values);
        values
    }

    /// Substitui as chaves cruas e agrupadas do indexador pelo estado lido do
    /// dispositivo (o armazenamento F16 compacto, se ativo, arredonda como nas
    /// escritas normais).
    pub(super) fn restore_index(&mut self, raw: &[f32], pooled: &[f32]) -> Result<(), ModelError> {
        if raw.len() != self.index_raw.len() || pooled.len() != self.index_pooled.len() {
            return Err(ModelError::InvalidConfig(
                "estado do indexador com dimensão inválida",
            ));
        }
        self.index_raw.write(0, raw);
        self.index_pooled.write(0, pooled);
        Ok(())
    }

    /// Quantidade máxima de blocos completos.
    pub(super) fn max_blocks(&self) -> usize {
        self.index_pooled.len() / self.indexer_dim
    }

    /// Chaves KV `[n_kv, capacity, head_dim]`.
    ///
    /// F32/F16 por empréstimo; quantizado, cópia desquantizada em F32.
    pub(super) fn keys(&self) -> Cow<'_, Tensor> {
        read_tensor(&self.keys, self.keys_dtype)
    }

    /// Valores KV `[n_kv, capacity, head_dim]`.
    pub(super) fn values(&self) -> Cow<'_, Tensor> {
        read_tensor(&self.values, self.values_dtype)
    }

    /// Indica armazenamento quantizado de K ou V.
    pub(super) fn is_quantized(&self) -> bool {
        self.keys_dtype.is_quantized() || self.values_dtype.is_quantized()
    }

    /// Lê só as células selecionadas de K como F32 compacto
    /// `[n_kv, selected.len(), head_dim]`.
    ///
    /// Evita desquantizar a capacidade inteira do cache quando o indexador
    /// atende poucas células.
    ///
    /// # Errors
    ///
    /// Retorna erro para célula fora da capacidade ou formato incompatível.
    pub(super) fn selected_keys_f32(&self, selected: &[usize]) -> Result<Vec<f32>, ModelError> {
        selected_rows_f32(&self.keys, selected, self.capacity, self.head_dim)
    }

    /// Lê só as células selecionadas de V como F32 compacto
    /// `[n_kv, selected.len(), head_dim]`.
    ///
    /// # Errors
    ///
    /// Retorna o mesmo tipo de erro de [`Self::selected_keys_f32`].
    pub(super) fn selected_values_f32(&self, selected: &[usize]) -> Result<Vec<f32>, ModelError> {
        selected_rows_f32(&self.values, selected, self.capacity, self.head_dim)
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
        if self.is_quantized() {
            for head in 0..self.n_kv_heads {
                let source = head * head_dim..(head + 1) * head_dim;
                let base = (head * capacity + position) * head_dim;
                write_row(&mut self.keys, self.keys_dtype, &keys[source.clone()], base)?;
                write_row(&mut self.values, self.values_dtype, &values[source], base)?;
            }
            return Ok(());
        }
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
        self.index_raw.write(base, key);
        Ok(())
    }

    /// Chave crua do indexador na posição `position`, convertida para F32.
    pub(super) fn raw_key(&self, position: usize) -> Result<Vec<f32>, ModelError> {
        if position >= self.capacity {
            return Err(ModelError::InvalidConfig(
                "chave crua do indexador fora da capacidade",
            ));
        }
        let base = position * self.indexer_dim;
        let mut key = vec![0.0f32; self.indexer_dim];
        self.index_raw.read_into(base, &mut key);
        Ok(key)
    }

    /// Guarda a chave agrupada (norma + RoPE já aplicadas) do bloco `block`.
    pub(super) fn write_pooled(&mut self, block: usize, key: &[f32]) -> Result<(), ModelError> {
        if block >= self.max_blocks() || key.len() != self.indexer_dim {
            return Err(ModelError::InvalidConfig(
                "chave agrupada do indexador com bloco ou dimensão inválida",
            ));
        }
        let base = block * self.indexer_dim;
        self.index_pooled.write(base, key);
        Ok(())
    }

    /// Copia a chave agrupada do bloco `block` para `out` em F32.
    pub(super) fn pooled_key_into(&self, block: usize, out: &mut [f32]) -> Result<(), ModelError> {
        if block >= self.max_blocks() || out.len() != self.indexer_dim {
            return Err(ModelError::InvalidConfig(
                "chave agrupada do indexador fora da capacidade",
            ));
        }
        let base = block * self.indexer_dim;
        self.index_pooled.read_into(base, out);
        Ok(())
    }
}

// Lê as posições selecionadas de um tensor KV `[n_kv, capacity, head_dim]`
// em layout compacto `[n_kv, selected.len(), head_dim]`, desquantizando só as
// linhas pedidas. `selected` já precisa estar dentro da capacidade.
fn selected_rows_f32(
    tensor: &Tensor,
    selected: &[usize],
    capacity: usize,
    head_dim: usize,
) -> Result<Vec<f32>, ModelError> {
    let dims = tensor.shape().dims();
    if dims.len() != 3 || dims[1] != capacity || dims[2] != head_dim {
        return Err(ModelError::InvalidConfig(
            "tensor KV com forma incompatível com o cache",
        ));
    }
    if selected.iter().any(|&position| position >= capacity) {
        return Err(ModelError::InvalidConfig(
            "célula selecionada fora da capacidade do cache",
        ));
    }
    let n_kv = dims[0];
    let total = n_kv
        .checked_mul(selected.len())
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or(ModelError::InvalidConfig("leitura KV excede usize"))?;
    let mut out = vec![0.0f32; total];
    match tensor.dtype() {
        DType::F32 => {
            let data = tensor
                .as_f32()
                .ok_or(ModelError::InvalidConfig("cache KV deve ser F32"))?;
            copy_selected_rows(data, &mut out, selected, capacity, head_dim);
        }
        DType::F16 => {
            let data = tensor
                .as_f16()
                .ok_or(ModelError::InvalidConfig("cache KV deve ser F16"))?;
            let converted: Vec<f32> = data.iter().map(|value| value.to_f32()).collect();
            copy_selected_rows(&converted, &mut out, selected, capacity, head_dim);
        }
        block_dtype @ (DType::Q8_0 | DType::Q4_0) => {
            let bytes = tensor
                .as_bytes()
                .ok_or(ModelError::InvalidConfig("cache KV deve ser quantizado"))?;
            let block_values = block_dtype.block_values();
            let block_bytes = block_dtype.block_bytes();
            if head_dim % block_values != 0 {
                return Err(ModelError::InvalidConfig(
                    "head_dim não é múltiplo do bloco do KV quantizado",
                ));
            }
            let row_bytes = head_dim / block_values * block_bytes;
            let row_stride = selected.len() * head_dim;
            for kv in 0..n_kv {
                for (slot, &position) in selected.iter().enumerate() {
                    let elem = (kv * capacity + position) * head_dim;
                    let byte = elem / block_values * block_bytes;
                    let src = &bytes[byte..byte + row_bytes];
                    let dst = &mut out[kv * row_stride + slot * head_dim..][..head_dim];
                    let result = match block_dtype {
                        DType::Q8_0 => lobster_core_quant::q8_0::dequantize_row(src, dst),
                        DType::Q4_0 => lobster_core_quant::q4_0::dequantize_row(src, dst),
                        _ => unreachable!("formato quantizado garantido acima"),
                    };
                    result.map_err(|_| ModelError::InvalidConfig("falha ao ler KV quantizado"))?;
                }
            }
        }
        _ => {
            return Err(ModelError::InvalidConfig(
                "tipo do cache KV incompatível com a atenção",
            ));
        }
    }
    Ok(out)
}

// Copia as células selecionadas de um tensor F32 `[n_kv, capacity, head_dim]`.
fn copy_selected_rows(
    data: &[f32],
    out: &mut [f32],
    selected: &[usize],
    capacity: usize,
    head_dim: usize,
) {
    let n_kv = data.len() / (capacity * head_dim);
    let row_stride = selected.len() * head_dim;
    for kv in 0..n_kv {
        for (slot, &position) in selected.iter().enumerate() {
            let src = (kv * capacity + position) * head_dim;
            let dst = kv * row_stride + slot * head_dim;
            out[dst..dst + head_dim].copy_from_slice(&data[src..src + head_dim]);
        }
    }
}
