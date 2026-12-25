//! Buffers de staging host-visíveis e cópias entre host e dispositivo.
//!
//! Os buffers de trabalho ficam em memória preferencialmente `DEVICE_LOCAL`;
//! o staging fica em memória host-visível e é emprestado de um pool entre
//! operações para evitar alocar e liberar memória a cada transferência. O
//! mapeamento é feito uma única vez na criação e mantido enquanto o staging
//! vive no pool, evitando mapear/desmapear a cada operação. Toda cópia é
//! submetida com o fence do contexto e as barreiras necessárias para que o
//! shader enxergue os dados copiados e o host enxergue as saídas.

use std::ptr::NonNull;

use ash::vk;
use lobster_core_backend::BackendError;

use crate::device::Context;
use crate::error::VulkanError;
use crate::memory::{destroy_raw, exec_error};

/// Limite de bytes mantidos no pool de stagings host-visíveis (64 MiB).
pub(crate) const STAGING_POOL_LIMIT_BYTES: u64 = 64 << 20;

/// Buffer host-visível temporário para subir ou ler dados do dispositivo.
///
/// O ponteiro `mapped` permanece válido entre a criação e a destruição do
/// buffer; o acesso é serializado pelo mutex do contexto.
pub(crate) struct StagingAlloc {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) size: u64,
    /// Indica se a memória é `HOST_COHERENT` (dispensa flush/invalidate).
    pub(crate) coherent: bool,
    /// Endereço mapeado da memória, válido durante toda a vida da alocação.
    pub(crate) mapped: NonNull<u8>,
}

// SAFETY: o ponteiro mapeado pertence à alocação e só é acessado pelo host
// enquanto o `Context` que o possui está bloqueado por seu mutex; a GPU
// sincroniza o acesso pelo fence de cada operação.
unsafe impl Send for StagingAlloc {}

impl Context {
    /// Aloca um buffer host-visível com uso explícito e mantém sua memória
    /// mapeada até a destruição.
    ///
    /// `size` precisa ser maior que zero e `usage` deve incluir as operações
    /// que o chamador fará com o buffer.
    pub(crate) fn allocate_host_raw(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<StagingAlloc, VulkanError> {
        let create_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `create_info` é válido; o buffer pertence a `self.device`.
        let buffer = unsafe { self.device.create_buffer(&create_info, None) }
            .map_err(|err| device_error("create_buffer", err))?;
        // SAFETY: `buffer` foi criado por `self.device`.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let Some((type_index, coherent)) = crate::memory::find_memory_type(
            &self.memory_properties,
            requirements.memory_type_bits,
            self.memory_flags,
        ) else {
            // SAFETY: buffer recém-criado e ainda sem memória.
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err(VulkanError::Device(
                "nenhum tipo de memória host-visível compatível".to_owned(),
            ));
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(type_index);
        // SAFETY: `alloc_info` descreve uma alocação válida para o dispositivo.
        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(memory) => memory,
            Err(err) => {
                // SAFETY: buffer ainda sem memória associada.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(device_error("allocate_memory", err));
            }
        };
        // SAFETY: `memory` tem tamanho >= requirements.size e offset 0 é
        // múltiplo do alinhamento exigido para buffers.
        if let Err(err) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: buffer e memória recém-criados e ainda não usados.
            unsafe { destroy_raw(&self.device, buffer, memory) };
            return Err(device_error("bind_buffer_memory", err));
        }
        // SAFETY: a memória está associada ao buffer e tem `requirements.size`
        // bytes; o mapeamento permanece válido até `unmap_memory` em `destroy_staging`.
        let ptr = match unsafe {
            self.device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        } {
            Ok(ptr) => ptr,
            Err(err) => {
                // SAFETY: buffer e memória recém-criados e ainda não usados.
                unsafe { destroy_raw(&self.device, buffer, memory) };
                return Err(device_error("map_memory", err));
            }
        };
        let Some(mapped) = NonNull::new(ptr.cast::<u8>()) else {
            // SAFETY: buffer e memória recém-criados e ainda não usados.
            unsafe { destroy_raw(&self.device, buffer, memory) };
            return Err(VulkanError::Device(
                "map_memory retornou ponteiro nulo".to_owned(),
            ));
        };
        Ok(StagingAlloc {
            buffer,
            memory,
            size,
            coherent,
            mapped,
        })
    }

    /// Obtém um buffer de staging do tamanho pedido, arredondado para múltiplo
    /// de 4 bytes, reutilizando o menor buffer livre do pool que comporte o
    /// tamanho ou alocando um novo com uso de transferência nos dois sentidos.
    pub(crate) fn create_staging(
        &mut self,
        op: &'static str,
        size: u64,
    ) -> Result<StagingAlloc, BackendError> {
        let size = crate::memory::padded_size(size);
        let best = self
            .staging_pool
            .iter()
            .enumerate()
            .filter(|(_, staging)| staging.size >= size)
            .min_by_key(|(_, staging)| staging.size)
            .map(|(index, _)| index);
        if let Some(index) = best {
            let staging = self.staging_pool.swap_remove(index);
            self.staging_pool_bytes = self.staging_pool_bytes.saturating_sub(staging.size);
            return Ok(staging);
        }
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        self.allocate_host_raw(size, usage)
            .map_err(|err| exec_error(op, err.to_string()))
    }

    /// Escreve regiões no staging a partir do host, preenchendo com zero o
    /// restante de cada região antes de copiar os bytes fornecidos.
    ///
    /// Cada região é `(offset, tamanho, dados)`; o tamanho e o offset precisam
    /// ser múltiplos de 4 e caber no buffer.
    pub(crate) fn write_staging_regions(
        &self,
        op: &'static str,
        staging: &StagingAlloc,
        regions: &[(u64, u64, &[u8])],
    ) -> Result<(), BackendError> {
        if regions.is_empty() {
            return Ok(());
        }
        for &(offset, size, data) in regions {
            let fits = offset
                .checked_add(size)
                .is_some_and(|end| end <= staging.size)
                && data.len() as u64 <= size
                && offset % 4 == 0
                && size % 4 == 0;
            if !fits {
                return Err(exec_error(
                    op,
                    "região de staging inválida ou fora do buffer".to_owned(),
                ));
            }
        }
        // SAFETY: o staging tem `staging.size` bytes mapeados; as regiões
        // foram validadas dentro dos limites e o staging não está em uso pela
        // GPU enquanto é escrito pelo host (operações são serializadas e o
        // fence é aguardado antes de reutilizar o buffer).
        unsafe {
            let base = staging.mapped.as_ptr();
            for &(offset, size, data) in regions {
                let dst = base.add(offset as usize);
                if !data.is_empty() {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                }
                if data.len() < size as usize {
                    // Apenas o padding além dos dados precisa ser zerado;
                    // regiões de escrita pura continuam zeradas por inteiro.
                    std::ptr::write_bytes(dst.add(data.len()), 0, size as usize - data.len());
                }
            }
            if !staging.coherent {
                let range = vk::MappedMemoryRange::default()
                    .memory(staging.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                if let Err(err) = self
                    .device
                    .flush_mapped_memory_ranges(std::slice::from_ref(&range))
                {
                    return Err(exec_error(
                        op,
                        format!("flush_mapped_memory_ranges: {err:?}"),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Lê regiões do staging para o host após o fence da cópia.
    ///
    /// Cada região é `(offset, quantidade_de_bytes)`; retorna um vetor por
    /// região na mesma ordem.
    pub(crate) fn read_staging_regions(
        &self,
        op: &'static str,
        staging: &StagingAlloc,
        regions: &[(u64, usize)],
    ) -> Result<Vec<Vec<u8>>, BackendError> {
        if regions.is_empty() {
            return Ok(Vec::new());
        }
        for &(offset, len) in regions {
            let fits = offset
                .checked_add(len as u64)
                .is_some_and(|end| end <= staging.size);
            if !fits {
                return Err(exec_error(
                    op,
                    "leitura de staging fora do buffer".to_owned(),
                ));
            }
        }
        // SAFETY: a memória mapeada cobre o buffer, as regiões foram validadas
        // e a GPU já concluiu as cópias no fence.
        unsafe {
            if !staging.coherent {
                let range = vk::MappedMemoryRange::default()
                    .memory(staging.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                if let Err(err) = self
                    .device
                    .invalidate_mapped_memory_ranges(std::slice::from_ref(&range))
                {
                    return Err(exec_error(
                        op,
                        format!("invalidate_mapped_memory_ranges: {err:?}"),
                    ));
                }
            }
            let base = staging.mapped.as_ptr();
            let mut out = Vec::with_capacity(regions.len());
            for &(offset, len) in regions {
                let src = base.add(offset as usize) as *const u8;
                out.push(std::slice::from_raw_parts(src, len).to_vec());
            }
            Ok(out)
        }
    }

    /// Devolve um staging ao pool ou o destrói se exceder o limite.
    pub(crate) fn release_staging(&mut self, staging: StagingAlloc) {
        let size = staging.size;
        if self.staging_pool_bytes.saturating_add(size) <= STAGING_POOL_LIMIT_BYTES {
            self.staging_pool_bytes = self.staging_pool_bytes.saturating_add(size);
            self.staging_pool.push(staging);
            return;
        }
        self.destroy_staging(staging);
    }

    /// Desmapeia e libera o buffer de staging e sua memória.
    pub(crate) fn destroy_staging(&self, staging: StagingAlloc) {
        // SAFETY: o staging foi criado por `self.device`, está mapeado e não é
        // mais usado após o fence ou depois de uma falha anterior à submissão.
        unsafe {
            self.device.unmap_memory(staging.memory);
            destroy_raw(&self.device, staging.buffer, staging.memory);
        }
    }
}

fn device_error(context: &str, result: vk::Result) -> VulkanError {
    VulkanError::Device(format!("{context}: {result:?}"))
}
