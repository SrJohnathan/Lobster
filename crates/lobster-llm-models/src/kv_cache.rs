//! KV cache em F32 para atenção autorregressiva com uma query por passo.

use lobster_core_tensor::{Shape, Tensor};

use crate::config::LlamaConfig;
use crate::error::ModelError;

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
        })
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
        let k_values = k.to_f32();
        let v_values = v.to_f32();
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
mod tests {
    use super::*;
    use crate::config::LlamaConfig;
    use lobster_core_tensor::F16;

    /// Configuração mínima para exercitar o cache.
    fn config() -> LlamaConfig {
        LlamaConfig {
            n_vocab: 4,
            n_embd: 8,
            n_layers: 2,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            n_ffn: 8,
            context_length: 4,
            rms_epsilon: 1e-5,
            rope_theta: 10_000.0,
            rope_dim: 4,
        }
    }

    #[test]
    fn escreve_e_le_posicoes_por_camada() {
        let mut cache = KvCache::new(&config(), 3).expect("cache");
        let k0 = Tensor::from_f32(Shape::new(vec![1, 4]), vec![1.0, 2.0, 3.0, 4.0]).expect("k0");
        let v0 = Tensor::from_f32(Shape::new(vec![1, 4]), vec![5.0, 6.0, 7.0, 8.0]).expect("v0");
        cache.write(0, 0, &k0, &v0).expect("escrever posição 0");

        // Posição 2 da camada 1, com chave em F16 para validar a conversão.
        let k2 = Tensor::from_f16(
            Shape::new(vec![1, 4]),
            vec![
                F16::from_f32(1.5),
                F16::from_f32(-2.0),
                F16::from_f32(0.25),
                F16::from_f32(4.0),
            ],
        )
        .expect("k2");
        let v2 = Tensor::from_f32(Shape::new(vec![1, 4]), vec![-1.0, 0.5, 2.0, 3.0]).expect("v2");
        cache.write(1, 2, &k2, &v2).expect("escrever posição 2");

        let keys0 = cache.keys(0).as_f32().expect("cache F32");
        assert_eq!(&keys0[0..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&keys0[4..12], &[0.0; 8]);
        let values0 = cache.values(0).as_f32().expect("cache F32");
        assert_eq!(&values0[0..4], &[5.0, 6.0, 7.0, 8.0]);

        let keys1 = cache.keys(1).as_f32().expect("cache F32");
        assert_eq!(&keys1[0..8], &[0.0; 8]);
        assert_eq!(&keys1[8..12], &[1.5, -2.0, 0.25, 4.0]);
        let values1 = cache.values(1).as_f32().expect("cache F32");
        assert_eq!(&values1[8..12], &[-1.0, 0.5, 2.0, 3.0]);

        assert!(matches!(
            cache.write(0, 3, &k0, &v0),
            Err(ModelError::ContextLengthExceeded { capacity: 3 })
        ));
    }

    #[test]
    fn advance_respeita_capacidade_e_reset_zera_len() {
        let mut cache = KvCache::new(&config(), 2).expect("cache");
        cache.advance().expect("primeiro token");
        cache.advance().expect("segundo token");
        assert!(matches!(
            cache.advance(),
            Err(ModelError::ContextLengthExceeded { capacity: 2 })
        ));
        assert_eq!(cache.len(), 2);
        cache.reset();
        assert!(cache.is_empty());
        cache.advance().expect("após reset");
    }
}
