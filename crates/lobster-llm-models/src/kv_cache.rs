//! KV cache para atenção autorregressiva com uma query por passo.
//!
//! O armazenamento é F32 por padrão e pode ser Q8_0/Q4_0 por tensor
//! (chaves e valores independentes, como `--cache-type-k/-v` do llama.cpp):
//! a escrita quantiza cada linha de cabeça bloco a bloco e a leitura
//! desquantiza o tensor inteiro para F32. A atenção continua recebendo
//! F32; o ganho é de memória (RAM host e, no plano de dispositivo, apenas
//! o armazenamento host — os buffers residentes seguem F32).

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};

use lobster_core_tensor::{DType, Shape, Tensor};

/// Empréstimo dos valores em F32 quando o tensor já é F32, sem clonar.
///
/// Tensores F32 são o caso comum na escrita do KV cache; evitar a cópia
/// elimina uma alocação e uma cópia de `n_kv * head_dim` valores por
/// camada e token.
fn f32_values(tensor: &Tensor) -> Cow<'_, [f32]> {
    match tensor.as_f32() {
        Some(data) => Cow::Borrowed(data),
        None => Cow::Owned(tensor.to_f32()),
    }
}

/// Lê um tensor do cache: F32 por empréstimo, quantizado desquantizado.
pub(crate) fn read_tensor(tensor: &Tensor, dtype: KvCacheDtype) -> Cow<'_, Tensor> {
    if !dtype.is_quantized() {
        return Cow::Borrowed(tensor);
    }
    let values = tensor.to_f32();
    Cow::Owned(
        Tensor::from_f32(tensor.shape().clone(), values)
            .expect("forma do tensor quantizado é preservada na desquantização"),
    )
}

/// Como [`read_tensor`], desquantizando só as primeiras `valid_positions`
/// de cada cabeça (o resto fica zero, como no tensor F32 inicializado).
///
/// O segmento válido de cada cabeça começa em fronteira de bloco porque
/// `head_dim` é múltiplo de 32. Formas fora de `[n_kv, capacity, head_dim]`
/// caem para a leitura completa.
pub(crate) fn read_tensor_valid(
    tensor: &Tensor,
    dtype: KvCacheDtype,
    valid_positions: usize,
) -> Cow<'_, Tensor> {
    if !dtype.is_quantized() {
        return Cow::Borrowed(tensor);
    }
    let dims = tensor.shape().dims();
    if dims.len() != 3 {
        return read_tensor(tensor, dtype);
    }
    if valid_positions == 0 {
        let zeros = vec![0.0f32; tensor.len()];
        return Cow::Owned(
            Tensor::from_f32(tensor.shape().clone(), zeros)
                .expect("forma do tensor quantizado é preservada"),
        );
    }
    let (n_kv, capacity, head_dim) = (dims[0], dims[1], dims[2]);
    let valid = valid_positions.min(capacity);
    let Some(block_dtype) = dtype.tensor_dtype() else {
        return read_tensor(tensor, dtype);
    };
    let mut values = vec![0.0f32; tensor.len()];
    let Some(bytes) = tensor.as_bytes() else {
        return read_tensor(tensor, dtype);
    };
    let elems_per_head = capacity * head_dim;
    let valid_elems = valid * head_dim;
    let valid_bytes = valid_elems / block_dtype.block_values() * block_dtype.block_bytes();
    for head in 0..n_kv {
        let src_elem = head * elems_per_head;
        let src_byte = src_elem / block_dtype.block_values() * block_dtype.block_bytes();
        let dst = &mut values[src_elem..src_elem + valid_elems];
        let src = &bytes[src_byte..src_byte + valid_bytes];
        let result = match dtype {
            KvCacheDtype::Q8_0 => lobster_core_quant::q8_0::dequantize_row(src, dst),
            KvCacheDtype::Q4_0 => lobster_core_quant::q4_0::dequantize_row(src, dst),
            KvCacheDtype::F32 => unreachable!("formato quantizado garantido acima"),
        };
        if result.is_err() {
            return read_tensor(tensor, dtype);
        }
    }
    Cow::Owned(
        Tensor::from_f32(tensor.shape().clone(), values)
            .expect("forma do tensor quantizado é preservada na desquantização"),
    )
}

/// Escreve uma linha de cabeça (`head_dim` valores) no destino informado.
///
/// `dst_element` é o índice do primeiro elemento da linha no layout
/// `[n_kv, capacity, head_dim]`; em formato quantizado a linha começa em
/// fronteira de bloco porque `head_dim` é múltiplo de 32 (validado na
/// criação do cache).
pub(crate) fn write_row(
    tensor: &mut Tensor,
    dtype: KvCacheDtype,
    values: &[f32],
    dst_element: usize,
) -> Result<(), ModelError> {
    match dtype.tensor_dtype() {
        None => {
            let data = tensor
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("KV cache deve ser F32"))?;
            data[dst_element..dst_element + values.len()].copy_from_slice(values);
            Ok(())
        }
        Some(block_dtype) => {
            let row_bytes = dtype.row_bytes(values.len());
            let byte = dst_element / block_dtype.block_values() * block_dtype.block_bytes();
            let bytes = tensor
                .as_bytes_mut()
                .ok_or(ModelError::InvalidConfig("KV cache deve ser quantizado"))?;
            dtype.quantize_row(values, &mut bytes[byte..byte + row_bytes])
        }
    }
}

use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::workspace::Workspace;

/// Identificador único de cada cache, usado por backends residentes.
static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Tipo de armazenamento de chaves/valores do KV cache.
///
/// Equivalente a `--cache-type-k`/`--cache-type-v` do llama.cpp. Formatos
/// quantizados exigem `head_dim` múltiplo dos valores por bloco (32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheDtype {
    /// Sem quantização (padrão histórico).
    #[default]
    F32,
    /// Blocos Q8_0 (32 valores, escala F16).
    Q8_0,
    /// Blocos Q4_0 (32 valores, escala F16 e viés).
    Q4_0,
}

impl KvCacheDtype {
    /// Lê `f32`, `q8_0` ou `q4_0` (sem diferenciar maiúsculas).
    ///
    /// # Errors
    ///
    /// Retorna erro para texto não reconhecido.
    pub fn parse(text: &str) -> Result<Self, ModelError> {
        match text.to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "q8_0" => Ok(Self::Q8_0),
            "q4_0" => Ok(Self::Q4_0),
            _ => Err(ModelError::InvalidConfig(
                "tipo de KV cache não suportado (use f32, q8_0 ou q4_0)",
            )),
        }
    }

    /// Nome estável do formato (`f32`, `q8_0`, `q4_0`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    /// Indica armazenamento quantizado por blocos.
    #[must_use]
    pub fn is_quantized(self) -> bool {
        !matches!(self, Self::F32)
    }

    /// Dtype de tensor correspondente, quando quantizado.
    fn tensor_dtype(self) -> Option<DType> {
        match self {
            Self::F32 => None,
            Self::Q8_0 => Some(DType::Q8_0),
            Self::Q4_0 => Some(DType::Q4_0),
        }
    }

    /// Valida o `head_dim` para o formato em uma linha de cabeça.
    ///
    /// # Errors
    ///
    /// Retorna erro se o formato for quantizado e o `head_dim` não for
    /// múltiplo dos valores por bloco.
    pub fn validate_head_dim(self, head_dim: usize) -> Result<(), ModelError> {
        if let Some(dtype) = self.tensor_dtype()
            && head_dim % dtype.block_values() != 0
        {
            return Err(ModelError::InvalidConfig(
                "head_dim não é múltiplo do bloco do KV quantizado",
            ));
        }
        Ok(())
    }

    /// Aloca um tensor zerado `[shape]` neste formato.
    pub(crate) fn alloc_zeros(self, shape: Shape) -> Result<Tensor, ModelError> {
        match self.tensor_dtype() {
            None => Ok(Tensor::zeros_f32(shape)?),
            Some(dtype) => {
                let elements = shape.element_count()?;
                let blocks = elements
                    .checked_div(dtype.block_values())
                    .ok_or(ModelError::InvalidConfig("forma do KV inválida"))?;
                let bytes = blocks
                    .checked_mul(dtype.block_bytes())
                    .ok_or(ModelError::InvalidConfig("tamanho do KV excede usize"))?;
                Ok(Tensor::from_quantized(dtype, shape, vec![0u8; bytes])?)
            }
        }
    }

    /// Bytes de uma linha de cabeça (`head_dim` valores) neste formato.
    fn row_bytes(self, head_dim: usize) -> usize {
        match self.tensor_dtype() {
            None => head_dim * 4,
            Some(dtype) => head_dim / dtype.block_values() * dtype.block_bytes(),
        }
    }

    /// Quantiza uma linha de cabeça (`head_dim` valores) em `out`.
    fn quantize_row(self, values: &[f32], out: &mut [u8]) -> Result<(), ModelError> {
        let err = || ModelError::InvalidConfig("falha ao quantizar KV");
        match self {
            Self::F32 => Err(ModelError::InvalidConfig(
                "quantização de KV chamada para formato F32",
            )),
            Self::Q8_0 => lobster_core_quant::q8_0::quantize_row(values, out).map_err(|_| err()),
            Self::Q4_0 => lobster_core_quant::q4_0::quantize_row(values, out).map_err(|_| err()),
        }
    }
}

/// Cache de chaves e valores de todas as camadas.
///
/// Cada camada guarda dois tensores de forma `[n_kv_heads, capacity, head_dim]`
/// no tipo de armazenamento configurado (F32 por padrão), com as posições
/// válidas em `0..len` de cada cabeça. A capacidade é fixada na criação e
/// não cresce; `reset` apenas zera `len`, deixando os dados antigos inertes
/// porque a atenção só lê `0..seq_len`.
pub struct KvCache {
    layers: Vec<LayerCache>,
    len: usize,
    /// Maior posição já escrita + 1 (inclui a escrita corrente antes do
    /// `advance` do chamador); limita a desquantização na leitura.
    written: usize,
    capacity: usize,
    n_kv: usize,
    head_dim: usize,
    keys_dtype: KvCacheDtype,
    values_dtype: KvCacheDtype,
    device_id: u64,
    /// Workspace de decode reutilizado entre forwards desta sessão.
    workspace: Option<Workspace>,
}

/// Tensores de chave e valor de uma camada.
struct LayerCache {
    keys: Tensor,
    values: Tensor,
}

impl std::fmt::Debug for KvCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvCache")
            .field("len", &self.len)
            .field("capacity", &self.capacity)
            .field("n_kv", &self.n_kv)
            .field("head_dim", &self.head_dim)
            .field("layers", &self.layers.len())
            .finish()
    }
}

impl KvCache {
    /// Aloca um cache vazio com a capacidade informada.
    ///
    /// # Errors
    ///
    /// Retorna erro se `capacity` for zero ou se a alocação falhar.
    pub fn new(config: &LlamaConfig, capacity: usize) -> Result<Self, ModelError> {
        Self::new_with_dtypes(config, capacity, KvCacheDtype::F32, KvCacheDtype::F32)
    }

    /// Aloca um cache com tipos de armazenamento independentes para K e V.
    ///
    /// Formatos quantizados exigem `head_dim` múltiplo de 32; a leitura
    /// ([`keys`](Self::keys)/[`values`](Self::values)) desquantiza para F32.
    ///
    /// # Errors
    ///
    /// Retorna erro se `capacity` for zero, se um formato quantizado não
    /// couber no `head_dim` ou se a alocação falhar.
    pub fn new_with_dtypes(
        config: &LlamaConfig,
        capacity: usize,
        keys_dtype: KvCacheDtype,
        values_dtype: KvCacheDtype,
    ) -> Result<Self, ModelError> {
        if capacity == 0 {
            return Err(ModelError::InvalidConfig(
                "capacidade do KV cache deve ser maior que zero",
            ));
        }
        keys_dtype.validate_head_dim(config.head_dim)?;
        values_dtype.validate_head_dim(config.head_dim)?;
        let shape = Shape::new(vec![config.n_kv_heads, capacity, config.head_dim]);
        let mut layers = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            layers.push(LayerCache {
                keys: keys_dtype.alloc_zeros(shape.clone())?,
                values: values_dtype.alloc_zeros(shape.clone())?,
            });
        }
        Ok(Self {
            layers,
            len: 0,
            written: 0,
            capacity,
            n_kv: config.n_kv_heads,
            head_dim: config.head_dim,
            keys_dtype,
            values_dtype,
            device_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            workspace: Some(Workspace::new(config)?),
        })
    }

    /// Tipo de armazenamento das chaves.
    #[must_use]
    pub fn keys_dtype(&self) -> KvCacheDtype {
        self.keys_dtype
    }

    /// Tipo de armazenamento dos valores.
    #[must_use]
    pub fn values_dtype(&self) -> KvCacheDtype {
        self.values_dtype
    }

    /// Retira o workspace de decode para reutilização durante um forward.
    pub(crate) fn take_workspace(&mut self) -> Option<Workspace> {
        self.workspace.take()
    }

    /// Devolve o workspace de decode ao cache após o forward.
    pub(crate) fn put_workspace(&mut self, workspace: Workspace) {
        self.workspace = Some(workspace);
    }

    /// Identificador estável deste cache para backends residentes.
    #[must_use]
    pub fn device_id(&self) -> u64 {
        self.device_id
    }

    /// Quantidade de posições já preenchidas.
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

    /// Reinicia o cache para reutilizá-lo em uma nova sequência.
    pub fn reset(&mut self) {
        self.len = 0;
        self.written = 0;
    }

    /// Encurta o cache para as `len` primeiras posições.
    ///
    /// As posições `0..len` continuam válidas (o prefixo K/V não é alterado);
    /// as posições seguintes ficam inertes e serão sobrescritas pelas próximas
    /// escritas. `written` não diminui, então a desquantização continua
    /// limitada às posições já escritas.
    ///
    /// # Errors
    ///
    /// Retorna [`ModelError::ContextLengthExceeded`] se `len` exceder a
    /// capacidade do cache.
    pub fn truncate(&mut self, len: usize) -> Result<(), ModelError> {
        if len > self.capacity {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        }
        self.len = len;
        self.written = self.written.max(len);
        Ok(())
    }

    /// Verifica se o cache foi alocado para a configuração informada.
    #[must_use]
    pub fn matches(&self, config: &LlamaConfig) -> bool {
        self.layers.len() == config.n_layers
            && self.n_kv == config.n_kv_heads
            && self.head_dim == config.head_dim
    }

    /// Chaves da camada informada, com forma `[n_kv, capacity, head_dim]`.
    ///
    /// Em F32 empresta o tensor armazenado; quantizado, devolve uma cópia
    /// desquantizada em F32 (a alocação é do tamanho da camada inteira).
    pub(crate) fn keys(&self, layer: usize) -> Cow<'_, Tensor> {
        read_tensor_valid(
            &self.layers[layer].keys,
            self.keys_dtype,
            self.written.max(self.len),
        )
    }

    /// Valores da camada informada, com forma `[n_kv, capacity, head_dim]`.
    ///
    /// Mesma regra de [`keys`](Self::keys) para o armazenamento quantizado.
    pub(crate) fn values(&self, layer: usize) -> Cow<'_, Tensor> {
        read_tensor_valid(
            &self.layers[layer].values,
            self.values_dtype,
            self.written.max(self.len),
        )
    }

    /// Tensor de chaves como armazenado (quantizado ou F32), sem desquantizar.
    ///
    /// Para o attach de dispositivo: buffers existentes reutilizam sem ler
    /// o host; na primeira criação o upload desquantiza para F32.
    pub(crate) fn keys_storage(&self, layer: usize) -> &Tensor {
        &self.layers[layer].keys
    }

    /// Tensor de valores como armazenado; ver [`keys_storage`](Self::keys_storage).
    pub(crate) fn values_storage(&self, layer: usize) -> &Tensor {
        &self.layers[layer].values
    }

    /// Escreve as chaves e valores de um token na posição `position`.
    ///
    /// `k` e `v` têm forma `[n_kv, head_dim]` (ou o equivalente 1D); cada
    /// cabeça KV é copiada para o seu bloco contíguo de posições no cache.
    pub(crate) fn write(
        &mut self,
        layer: usize,
        position: usize,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<(), ModelError> {
        if position >= self.capacity {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        }
        let k_values = f32_values(k);
        let v_values = f32_values(v);
        self.written = self.written.max(position + 1);
        for head in 0..self.n_kv {
            let src = head * self.head_dim..(head + 1) * self.head_dim;
            let dst = (head * self.capacity + position) * self.head_dim;
            // Borrows sequenciais: chaves primeiro, valores depois.
            write_row(
                &mut self.layers[layer].keys,
                self.keys_dtype,
                &k_values[src.clone()],
                dst,
            )?;
            write_row(
                &mut self.layers[layer].values,
                self.values_dtype,
                &v_values[src],
                dst,
            )?;
        }
        Ok(())
    }

    /// Escreve `count` tokens de chaves/valores a partir de `start_position`.
    ///
    /// `k` e `v` têm `count * n_kv * head_dim` valores na ordem
    /// `[token, cabeça KV, head_dim]` (qualquer forma com esse total).
    pub(crate) fn write_batch(
        &mut self,
        layer: usize,
        start_position: usize,
        k: &Tensor,
        v: &Tensor,
        count: usize,
    ) -> Result<(), ModelError> {
        let Some(end) = start_position.checked_add(count) else {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        };
        if end > self.capacity {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        }
        let kv_len = self.n_kv * self.head_dim;
        let expected = count
            .checked_mul(kv_len)
            .ok_or(ModelError::InvalidConfig("tamanho do lote excede usize"))?;
        let k_values = f32_values(k);
        let v_values = f32_values(v);
        if k_values.len() != expected || v_values.len() != expected {
            return Err(ModelError::InvalidConfig(
                "tensor de K/V com tamanho incompatível com o lote",
            ));
        }
        self.written = self.written.max(end);
        for t in 0..count {
            let token_base = t * kv_len;
            for head in 0..self.n_kv {
                let src = token_base + head * self.head_dim;
                let dst = (head * self.capacity + start_position + t) * self.head_dim;
                write_row(
                    &mut self.layers[layer].keys,
                    self.keys_dtype,
                    &k_values[src..src + self.head_dim],
                    dst,
                )?;
                write_row(
                    &mut self.layers[layer].values,
                    self.values_dtype,
                    &v_values[src..src + self.head_dim],
                    dst,
                )?;
            }
        }
        Ok(())
    }

    /// Avança `count` posições após processar um lote de tokens.
    pub(crate) fn advance_by(&mut self, count: usize) -> Result<(), ModelError> {
        let Some(new_len) = self.len.checked_add(count) else {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        };
        if new_len > self.capacity {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        }
        self.len = new_len;
        Ok(())
    }

    /// Avança a quantidade de posições preenchidas após processar um token.
    pub(crate) fn advance(&mut self) -> Result<(), ModelError> {
        if self.len >= self.capacity {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        }
        self.len += 1;
        Ok(())
    }
}

#[cfg(test)]
#[path = "kv_cache_tests.rs"]
mod tests;
