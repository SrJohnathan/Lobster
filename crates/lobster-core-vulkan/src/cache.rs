//! Cache persistente de pesos no dispositivo Vulkan.
//!
//! Cada peso é enviado uma única vez por identidade de conteúdo do tensor
//! ([`Tensor::content_id`]) e reutilizado nas operações seguintes. Os buffers
//! ficam no dispositivo (lajes ou alocações dedicadas) e permanecem vivos no
//! cache. Entradas são removidas em ordem LRU quando o cache excede o
//! orçamento, exceto as que estão em uso pela operação atual.

use std::collections::HashMap;

use ash::Device;
use ash::vk;

use crate::memory::{BufferAlloc, release_alloc};
use crate::slab::SlabPool;

/// Orçamento padrão do cache de pesos em bytes (1 GiB).
pub(crate) const WEIGHT_CACHE_BUDGET_BYTES: u64 = 1 << 30;

/// Entrada persistente do cache de pesos.
struct CachedWeight {
    alloc: BufferAlloc,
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
    pub(crate) fn get(&mut self, key: u64) -> Option<(vk::Buffer, u64)> {
        let entry = self.entries.get_mut(&key)?;
        entry.last_use = self.clock;
        Some((entry.alloc.buffer, entry.alloc.size))
    }

    /// Insere um buffer já preenchido, removendo entradas LRU se necessário.
    ///
    /// Retorna quantas entradas foram removidas. Entradas acessadas na
    /// operação atual nunca são removidas.
    pub(crate) fn insert(
        &mut self,
        device: &Device,
        slabs: &mut SlabPool,
        key: u64,
        alloc: BufferAlloc,
    ) -> u64 {
        if self.entries.contains_key(&key) {
            return 0;
        }
        let size = alloc.size;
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
                let entry_size = entry.alloc.size;
                release_alloc(device, slabs, entry.alloc);
                self.bytes = self.bytes.saturating_sub(entry_size);
                evicted += 1;
            }
        }
        self.bytes = self.bytes.saturating_add(size);
        self.entries.insert(
            key,
            CachedWeight {
                alloc,
                last_use: self.clock,
            },
        );
        evicted
    }

    /// Libera todos os buffers e memórias do cache, antes de destruir o
    /// dispositivo lógico.
    pub(crate) fn destroy_all(&mut self, device: &Device, slabs: &mut SlabPool) {
        for (_, entry) in self.entries.drain() {
            release_alloc(device, slabs, entry.alloc);
        }
        self.bytes = 0;
    }
}
