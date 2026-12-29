//! KV cache em F32 para atenção autorregressiva com uma query por passo.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};

use lobster_core_tensor::{Shape, Tensor};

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

use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::workspace::Workspace;

/// Identificador único de cada cache, usado por backends residentes.
static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Cache de chaves e valores de todas as camadas.
///
/// Cada camada guarda dois tensores de forma `[n_kv_heads, capacity, head_dim]`
/// em F32, com as posições válidas em `0..len` de cada cabeça. A capacidade é
/// fixada na criação e não cresce; `reset` apenas zera `len`, deixando os
/// dados antigos inertes porque a atenção só lê `0..seq_len`.
pub struct KvCache {
    layers: Vec<LayerCache>,
    len: usize,
    capacity: usize,
    n_kv: usize,
    head_dim: usize,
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
        if capacity == 0 {
            return Err(ModelError::InvalidConfig(
                "capacidade do KV cache deve ser maior que zero",
            ));
        }
        let shape = Shape::new(vec![config.n_kv_heads, capacity, config.head_dim]);
        let mut layers = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            layers.push(LayerCache {
                keys: Tensor::zeros_f32(shape.clone())?,
                values: Tensor::zeros_f32(shape.clone())?,
            });
        }
        Ok(Self {
            layers,
            len: 0,
            capacity,
            n_kv: config.n_kv_heads,
            head_dim: config.head_dim,
            device_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            workspace: Some(Workspace::new(config)?),
        })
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
    }

    /// Verifica se o cache foi alocado para a configuração informada.
    #[must_use]
    pub fn matches(&self, config: &LlamaConfig) -> bool {
        self.layers.len() == config.n_layers
            && self.n_kv == config.n_kv_heads
            && self.head_dim == config.head_dim
    }

    /// Chaves da camada informada, com forma `[n_kv, capacity, head_dim]`.
    pub(crate) fn keys(&self, layer: usize) -> &Tensor {
        &self.layers[layer].keys
    }

    /// Valores da camada informada, com forma `[n_kv, capacity, head_dim]`.
    pub(crate) fn values(&self, layer: usize) -> &Tensor {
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
        let layer_cache = &mut self.layers[layer];
        let keys = layer_cache
            .keys
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("KV cache deve ser F32"))?;
        let values = layer_cache
            .values
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("KV cache deve ser F32"))?;

        for head in 0..self.n_kv {
            let src = head * self.head_dim..(head + 1) * self.head_dim;
            let dst = (head * self.capacity + position) * self.head_dim;
            let dst = dst..dst + self.head_dim;
            keys[dst.clone()].copy_from_slice(&k_values[src.clone()]);
            values[dst].copy_from_slice(&v_values[src]);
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
        let layer_cache = &mut self.layers[layer];
        let keys = layer_cache
            .keys
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("KV cache deve ser F32"))?;
        let values = layer_cache
            .values
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("KV cache deve ser F32"))?;
        for t in 0..count {
            let token_base = t * kv_len;
            for head in 0..self.n_kv {
                let src = token_base + head * self.head_dim;
                let dst = (head * self.capacity + start_position + t) * self.head_dim;
                keys[dst..dst + self.head_dim].copy_from_slice(&k_values[src..src + self.head_dim]);
                values[dst..dst + self.head_dim]
                    .copy_from_slice(&v_values[src..src + self.head_dim]);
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
