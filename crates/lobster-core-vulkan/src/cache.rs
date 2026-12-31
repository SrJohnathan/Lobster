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

/// Orçamento automático para o total de pesos pré-carregados.
///
/// Usa o total quando cabe em 2/3 da memória `DEVICE_LOCAL`; se o heap não é
/// conhecido (`device_local == 0`), confia apenas no total informado.
pub(crate) fn desired_auto_budget(total: u64, device_local: u64) -> u64 {
    let cap = device_local.saturating_mul(2) / 3;
    if cap == 0 { total } else { total.min(cap) }
}

/// Mensagem de aviso quando os pesos excedem o orçamento efetivo do cache.
pub(crate) fn budget_warning(total: u64, budget: u64) -> Option<String> {
    if total <= budget {
        return None;
    }
    Some(format!(
        "vulkan: aviso: pesos pré-carregados ({:.1} MiB) excedem o orçamento do cache ({:.1} MiB); pesos serão reenviados durante a execução",
        total as f64 / (1024.0 * 1024.0),
        budget as f64 / (1024.0 * 1024.0),
    ))
}

/// Identificador de um peso no cache: conteúdo do tensor e layout no
/// dispositivo.
pub(crate) type WeightKey = (u64, u8);

/// Layout bruto: os bytes do tensor exatamente como no GGUF/host.
pub(crate) const LAYOUT_RAW: u8 = 0;
/// Layout de planos do Q8_0 consumido por `mat_mul_q8_0`
/// (ver [`crate::q8_0_layout`]).
pub(crate) const LAYOUT_Q8_0_PLANES: u8 = 1;

/// Entrada persistente do cache de pesos.
struct CachedWeight {
    alloc: BufferAlloc,
    last_use: u64,
}

/// Cache LRU de buffers de pesos do dispositivo.
pub(crate) struct WeightCache {
    entries: HashMap<WeightKey, CachedWeight>,
    bytes: u64,
    clock: u64,
    budget: u64,
    /// `true` quando o orçamento veio de configuração explícita (API ou
    /// ambiente) e não deve ser ajustado automaticamente pela pré-carga.
    explicit_budget: bool,
}

impl WeightCache {
    /// Cria um cache vazio com um orçamento explícito em bytes.
    pub(crate) fn with_budget(budget: u64) -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            clock: 0,
            budget,
            explicit_budget: true,
        }
    }

    /// Cria um cache com orçamento inicial que pode ser ampliado pela
    /// pré-carga de pesos lineares até o limite do dispositivo.
    pub(crate) fn with_auto_budget(initial: u64) -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            clock: 0,
            budget: initial,
            explicit_budget: false,
        }
    }

    /// Ajusta o orçamento automático (ignorado se foi definido explicitamente).
    pub(crate) fn set_auto_budget(&mut self, budget: u64) {
        if !self.explicit_budget {
            self.budget = budget;
        }
    }

    /// Orçamento efetivo em bytes.
    pub(crate) fn budget(&self) -> u64 {
        self.budget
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
    pub(crate) fn get(&mut self, key: WeightKey) -> Option<(vk::Buffer, u64)> {
        let entry = self.entries.get_mut(&key)?;
        entry.last_use = self.clock;
        Some((entry.alloc.buffer, entry.alloc.size))
    }

    /// Insere um buffer já preenchido, removendo entradas LRU se necessário.
    ///
    /// Retorna quantas entradas foram removidas e quantos bytes de memória
    /// dedicada foram liberados. Entradas acessadas na operação atual nunca
    /// são removidas.
    pub(crate) fn insert(
        &mut self,
        device: &Device,
        slabs: &mut SlabPool,
        key: WeightKey,
        alloc: BufferAlloc,
    ) -> (u64, u64) {
        if self.entries.contains_key(&key) {
            return (0, 0);
        }
        let size = alloc.size;
        let mut evicted = 0;
        let mut freed_bytes = 0u64;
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
                freed_bytes = freed_bytes.saturating_add(entry.alloc.memory_bytes);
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
        (evicted, freed_bytes)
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

#[cfg(test)]
mod tests {
    use super::{WeightCache, budget_warning, desired_auto_budget};

    // O orçamento automático acompanha o total pré-carregado; o explícito não.
    #[test]
    fn orcamento_automatico_ajusta_mas_explicito_ignora() {
        let mut automatic = WeightCache::with_auto_budget(1024);
        automatic.set_auto_budget(4096);
        assert_eq!(automatic.budget(), 4096);

        let mut explicit = WeightCache::with_budget(1024);
        explicit.set_auto_budget(4096);
        assert_eq!(explicit.budget(), 1024);
    }

    // O ajuste automático cabe no total e respeita o teto de 2/3 do heap.
    #[test]
    fn orcamento_automatico_respeita_limite_do_dispositivo() {
        assert_eq!(desired_auto_budget(4096, 0), 4096);
        assert_eq!(desired_auto_budget(4096, 1024 * 1024), 4096);
        assert_eq!(desired_auto_budget(4096, 6000), 4000);
        assert_eq!(desired_auto_budget(4096, 3000), 2000);
    }

    // O aviso só aparece quando o total ultrapassa o orçamento efetivo.
    #[test]
    fn aviso_de_pesos_acima_do_orcamento() {
        assert!(budget_warning(1024, 2048).is_none());
        let warning = budget_warning(3 << 20, 2 << 20).expect("aviso");
        assert!(warning.contains("3.0 MiB"));
        assert!(warning.contains("2.0 MiB"));
    }
}
