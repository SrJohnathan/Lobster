//! Cache persistente de pesos no dispositivo WGPU.
//!
//! Cada peso é enviado uma única vez por identidade de conteúdo do tensor
//! ([`Tensor::content_id`]) e reutilizado nas operações seguintes. Entradas são
//! removidas em ordem LRU quando o cache excede o orçamento, exceto as que estão
//! em uso pela operação atual. Pesos individuais maiores que o orçamento ainda
//! são aceitos, mas não podem coexistir com outros no cache.

use std::collections::HashMap;

use wgpu::{Buffer, BufferDescriptor, BufferUsages};

use crate::memory::padded_size;

/// Orçamento padrão do cache de pesos em bytes (1 GiB).
pub(crate) const WEIGHT_CACHE_BUDGET_BYTES: u64 = 1 << 30;

/// Entrada persistente do cache de pesos.
struct CachedWeight {
    buffer: Buffer,
    size: u64,
    last_use: u64,
}

/// Cache LRU de buffers de pesos do dispositivo.
pub(crate) struct WeightCache {
    entries: HashMap<u64, CachedWeight>,
    bytes: u64,
    clock: u64,
    budget: u64,
}

impl WeightCache {
    /// Cria um cache vazio com um orçamento explícito em bytes.
    pub(crate) fn with_budget(budget: u64) -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            clock: 0,
            budget,
        }
    }

    /// Total de bytes atualmente ocupados por buffers de pesos.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Inicia uma operação, marcando o instante lógico usado nas entradas
    /// acessadas nesta chamada (que ficam protegidas contra remoção).
    pub(crate) fn start_operation(&mut self) {
        self.clock = self.clock.wrapping_add(1);
        if self.clock == 0 {
            self.clock = 1;
        }
    }

    /// Busca um buffer pelo identificador de conteúdo, atualizando o LRU.
    pub(crate) fn get(&mut self, key: u64) -> Option<(Buffer, u64)> {
        let entry = self.entries.get_mut(&key)?;
        entry.last_use = self.clock;
        Some((entry.buffer.clone(), entry.size))
    }

    /// Insere um buffer já preenchido, removendo entradas LRU se necessário.
    ///
    /// Retorna quantas entradas foram removidas. Entradas acessadas na
    /// operação atual nunca são removidas.
    pub(crate) fn insert(&mut self, key: u64, buffer: Buffer, size: u64) -> u64 {
        if self.entries.contains_key(&key) {
            return 0;
        }
        let mut evicted = 0;
        while self.bytes.saturating_add(size) > self.budget {
            let Some(oldest) = self
                .entries
                .iter()
                .filter(|(_, entry)| entry.last_use != self.clock)
                .min_by_key(|(_, entry)| entry.last_use)
                .map(|(&old_key, _)| old_key)
            else {
                break;
            };
            if let Some(entry) = self.entries.remove(&oldest) {
                entry.buffer.destroy();
                self.bytes = self.bytes.saturating_sub(entry.size);
                evicted += 1;
            }
        }
        self.bytes = self.bytes.saturating_add(size);
        self.entries.insert(
            key,
            CachedWeight {
                buffer,
                size,
                last_use: self.clock,
            },
        );
        evicted
    }
}

impl Drop for WeightCache {
    fn drop(&mut self) {
        for (_, entry) in self.entries.drain() {
            entry.buffer.destroy();
        }
        self.bytes = 0;
    }
}

/// Cria um buffer de armazenamento persistente para um peso.
pub(crate) fn create_weight_buffer(device: &wgpu::Device, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("lobster-weight"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Calcula o tamanho físico alinhado de um buffer de peso.
pub(crate) fn weight_buffer_size(logical_len: usize) -> u64 {
    padded_size(logical_len as u64)
}
