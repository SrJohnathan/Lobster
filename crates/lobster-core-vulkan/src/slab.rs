//! Alocador em lajes (slabs) de memória de dispositivo Vulkan.
//!
//! `vkAllocateMemory` custa centenas de microssegundos mesmo para blocos
//! pequenos; criar dezenas de buffers temporários, pesos ou camadas de KV
//! dominava a carga do modelo e o primeiro prefill. Este módulo reserva
//! blocos grandes de memória por tipo e cria os buffers em subfaixas
//! alinhadas, mantendo intervalos livres com coalescência para reutilização
//! quando pesos e caches K/V são liberados por evicção LRU.

use ash::vk;

use crate::error::VulkanError;

/// Tamanho mínimo de uma laje nova (64 MiB).
pub(crate) const SLAB_BYTES: u64 = 64 << 20;

/// Acima deste tamanho o buffer usa alocação dedicada, sem ocupar uma laje.
const SLAB_MAX_ALLOC: u64 = 64 << 20;

/// Intervalo livre dentro de uma laje.
#[derive(Clone, Copy)]
struct FreeBlock {
    offset: u64,
    size: u64,
}

/// Laje de memória de dispositivo de um único tipo.
struct Slab {
    memory: vk::DeviceMemory,
    type_index: u32,
    free: Vec<FreeBlock>,
}

/// Posição reservada de um buffer dentro de uma laje.
#[derive(Clone, Copy)]
pub(crate) struct SlabBlock {
    /// Índice da laje em [`SlabPool::slabs`].
    pub(crate) slab: usize,
    /// Offset alinhado dentro da memória da laje.
    pub(crate) offset: u64,
    /// Bytes reservados (já alinhados) para o buffer.
    pub(crate) reserved: u64,
}

/// Conjunto de lajes de memória de dispositivo com listas de livres.
pub(crate) struct SlabPool {
    slabs: Vec<Slab>,
    alignment: u64,
    /// Soma dos bytes de memória reservados pelas lajes criadas.
    bytes: u64,
}

impl SlabPool {
    /// Cria um pool vazio com o alinhamento exigido para buffers.
    ///
    /// O alinhamento precisa ser múltiplo do exigido pelo dispositivo para
    /// bind de buffers (alinhamento de offset de storage buffer, granularidade
    /// buffer/imagem e alinhamento de mapeamento), com piso de 256 bytes.
    pub(crate) fn new(alignment: u64) -> Self {
        Self {
            slabs: Vec::new(),
            alignment: alignment.max(256),
            bytes: 0,
        }
    }

    /// Soma dos bytes de memória de dispositivo reservados pelas lajes.
    pub(crate) fn total_bytes(&self) -> u64 {
        self.bytes
    }

    /// Memória da laje indicada, usada para bind do buffer.
    pub(crate) fn memory(&self, slab: usize) -> vk::DeviceMemory {
        self.slabs[slab].memory
    }

    /// Reserva `size` bytes no tipo de memória `type_index`.
    ///
    /// Retorna `Ok(None)` quando o tamanho passa de [`SLAB_MAX_ALLOC`] e o
    /// chamador deve usar alocação dedicada. Em erro de `vkAllocateMemory`
    /// nenhum estado parcial fica no pool.
    pub(crate) fn allocate(
        &mut self,
        device: &ash::Device,
        type_index: u32,
        size: u64,
    ) -> Result<Option<SlabBlock>, VulkanError> {
        if size > SLAB_MAX_ALLOC {
            return Ok(None);
        }
        let need = align_up(size, self.alignment);
        if let Some(placement) = self.carve(type_index, need) {
            return Ok(Some(placement));
        }
        let slab_bytes = align_up(SLAB_BYTES.max(need), self.alignment);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(slab_bytes)
            .memory_type_index(type_index);
        // SAFETY: `info` descreve uma alocação válida do tipo escolhido pelo
        // chamador a partir das propriedades do dispositivo.
        let memory = unsafe { device.allocate_memory(&info, None) }.map_err(|err| {
            VulkanError::Device(format!("allocate_memory (laje de {slab_bytes} B): {err:?}"))
        })?;
        self.slabs.push(Slab {
            memory,
            type_index,
            free: vec![FreeBlock {
                offset: 0,
                size: slab_bytes,
            }],
        });
        self.bytes = self.bytes.saturating_add(slab_bytes);
        let slab = self.slabs.len() - 1;
        self.carve_in(slab, need)
            .map(Some)
            .ok_or_else(|| VulkanError::Device("laje recém-criada sem espaço".to_owned()))
    }

    /// Devolve uma subfaixa à lista de livres da laje, coalescendo vizinhos.
    pub(crate) fn free(&mut self, block: SlabBlock) {
        let Some(slab) = self.slabs.get_mut(block.slab) else {
            return;
        };
        let insert = slab
            .free
            .iter()
            .position(|free| free.offset > block.offset)
            .unwrap_or(slab.free.len());
        slab.free.insert(
            insert,
            FreeBlock {
                offset: block.offset,
                size: block.reserved,
            },
        );
        // Coalesce com o próximo e depois com o anterior; a ordem por offset
        // garante que uma passada resolve os dois lados.
        if insert + 1 < slab.free.len() {
            let current = slab.free[insert];
            let next = slab.free[insert + 1];
            if current.offset + current.size == next.offset {
                slab.free[insert].size = current.size + next.size;
                slab.free.remove(insert + 1);
            }
        }
        if insert > 0 {
            let previous = slab.free[insert - 1];
            let current = slab.free[insert];
            if previous.offset + previous.size == current.offset {
                slab.free[insert - 1].size = previous.size + current.size;
                slab.free.remove(insert);
            }
        }
    }

    /// Procura uma laje do tipo indicado com bloco livre suficiente.
    fn carve(&mut self, type_index: u32, need: u64) -> Option<SlabBlock> {
        let candidates: Vec<usize> = self
            .slabs
            .iter()
            .enumerate()
            .filter(|(_, slab)| slab.type_index == type_index)
            .map(|(index, _)| index)
            .collect();
        for index in candidates {
            if let Some(placement) = self.carve_in(index, need) {
                return Some(placement);
            }
        }
        None
    }

    /// Retira `need` bytes da primeira subfaixa livre que comporta.
    fn carve_in(&mut self, slab: usize, need: u64) -> Option<SlabBlock> {
        let slab_ref = self.slabs.get_mut(slab)?;
        let position = slab_ref.free.iter().position(|free| free.size >= need)?;
        let block = slab_ref.free[position];
        let offset = block.offset;
        if block.size == need {
            slab_ref.free.remove(position);
        } else {
            slab_ref.free[position] = FreeBlock {
                offset: offset + need,
                size: block.size - need,
            };
        }
        Some(SlabBlock {
            slab,
            offset,
            reserved: need,
        })
    }

    /// Libera todas as memórias das lajes; os buffers já devem ter sido
    /// destruídos pelo chamador.
    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        for slab in self.slabs.drain(..) {
            // SAFETY: a memória foi criada por `device` e todos os buffers
            // ligados a ela já foram destruídos.
            unsafe { device.free_memory(slab.memory, None) };
        }
    }
}

/// Arredonda `value` para cima até múltiplo de `alignment`.
fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment).saturating_mul(alignment)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cria um pool com uma laje fictícia de `size` bytes (sem tocar no driver).
    fn pool_with_slab(size: u64) -> SlabPool {
        let mut pool = SlabPool::new(256);
        pool.slabs.push(Slab {
            memory: vk::DeviceMemory::null(),
            type_index: 0,
            free: vec![FreeBlock { offset: 0, size }],
        });
        pool
    }

    #[test]
    fn alinha_reservas_e_endereca_subfaixas() {
        let mut pool = pool_with_slab(4096);
        let first = pool.carve(0, 256).expect("primeiro bloco");
        let second = pool.carve(0, 512).expect("segundo bloco");
        assert_eq!(first.offset, 0);
        assert_eq!(second.offset, 256);
        assert_eq!(first.reserved, 256);
        assert_eq!(second.reserved, 512);
    }

    #[test]
    fn reutiliza_espaco_liberado_e_coalesce() {
        let mut pool = pool_with_slab(1024);
        let a = pool.carve(0, 256).expect("a");
        let b = pool.carve(0, 256).expect("b");
        let c = pool.carve(0, 256).expect("c");
        assert_eq!(c.offset, 512);
        pool.free(b);
        // O bloco liberado é reutilizado antes de estender o fim da laje.
        let d = pool.carve(0, 256).expect("d");
        assert_eq!(d.offset, b.offset);
        pool.free(a);
        pool.free(d);
        pool.free(c);
        // Após coalescer tudo, a laje volta a ser um único bloco de 1024 bytes.
        assert_eq!(pool.slabs[0].free.len(), 1);
        assert_eq!(pool.slabs[0].free[0].offset, 0);
        assert_eq!(pool.slabs[0].free[0].size, 1024);
        let full = pool.carve(0, 1024).expect("laje inteira");
        assert_eq!(full.offset, 0);
        assert!(pool.carve(0, 256).is_none());
    }

    #[test]
    fn reserva_respeita_tipo_de_memoria() {
        let mut pool = pool_with_slab(512);
        assert!(pool.carve(1, 256).is_none());
        assert!(pool.carve(0, 512).is_some());
    }

    #[test]
    fn alinhamento_arredonda_para_cima() {
        assert_eq!(align_up(1, 256), 256);
        assert_eq!(align_up(256, 256), 256);
        assert_eq!(align_up(257, 256), 512);
    }
}
