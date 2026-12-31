//! Alocação de buffers do dispositivo, cache de pesos e utilitários de memória.
//!
//! Buffers de trabalho e pesos ficam preferencialmente em memória `DEVICE_LOCAL`
//! (VRAM em GPUs discretas); quando o dispositivo não oferece esse tipo, a
//! alocação recorre à memória host-visível. Transferências do host usam
//! buffers de staging de `transfer.rs`.

use std::time::Instant;

use ash::vk;
use lobster_core_backend::BackendError;
use lobster_core_tensor::Tensor;

use crate::device::Context;
use crate::error::VulkanError;
use crate::slab::{SlabBlock, SlabPool};

/// Limite de bytes mantidos no pool de buffers temporários (64 MiB).
///
/// O pool evita alocar e liberar buffers de dispositivo a cada operação;
/// buffers além do limite são destruídos ao serem liberados.
pub(crate) const TEMP_POOL_LIMIT_BYTES: u64 = 64 << 20;

/// Buffer de dispositivo com memória dedicada ou subfaixa de uma laje.
pub(crate) struct BufferAlloc {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    /// Tamanho lógico arredondado para múltiplo de 4 bytes.
    pub(crate) size: u64,
    /// Posição na laje quando a memória é compartilhada; `None` quando é
    /// dedicada (nesse caso `memory` é liberada junto com o buffer).
    pub(crate) slab: Option<SlabBlock>,
    /// Bytes de memória dedicada efetivamente alocados (0 para subfaixa de
    /// laje, cuja memória é contada na criação da laje e não é liberada).
    pub(crate) memory_bytes: u64,
}

impl Context {
    /// Aloca um buffer de dispositivo (preferencialmente `DEVICE_LOCAL`) com
    /// uso de armazenamento e transferência nos dois sentidos.
    ///
    /// Buffers que cabem em uma laje são ligados a uma subfaixa alinhada de
    /// memória compartilhada; os demais recebem memória dedicada. O custo de
    /// `vkAllocateMemory` fica restrito à criação das lajes.
    pub(crate) fn allocate_device_raw(&mut self, size: u64) -> Result<BufferAlloc, VulkanError> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let create_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `create_info` é válido; o buffer pertence a `self.device`.
        let buffer = unsafe { self.device.create_buffer(&create_info, None) }
            .map_err(|err| device_error("create_buffer", err))?;
        // SAFETY: `buffer` foi criado por `self.device`.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let chosen = find_memory_type(
            &self.memory_properties,
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|| {
            find_memory_type(
                &self.memory_properties,
                requirements.memory_type_bits,
                self.memory_flags,
            )
        });
        let Some((type_index, _)) = chosen else {
            // SAFETY: buffer recém-criado e ainda sem memória.
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err(VulkanError::Device(
                "nenhum tipo de memória compatível".to_owned(),
            ));
        };
        let slab_before = self.slabs.total_bytes();
        let placement = self
            .slabs
            .allocate(&self.device, type_index, requirements.size);
        let slab_growth = self.slabs.total_bytes().saturating_sub(slab_before);
        if slab_growth > 0 {
            self.record_device_alloc(slab_growth);
        }
        let placement = match placement {
            Ok(placement) => placement,
            Err(err) => {
                // SAFETY: buffer recém-criado e ainda sem memória.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };
        if let Some(block) = placement {
            let memory = self.slabs.memory(block.slab);
            // SAFETY: a laje tem `reserved` bytes a partir de `offset`
            // alinhado e o buffer é recém-criado e ainda sem memória.
            if let Err(err) =
                unsafe { self.device.bind_buffer_memory(buffer, memory, block.offset) }
            {
                self.slabs.free(block);
                // SAFETY: buffer recém-criado e ainda sem memória.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(device_error("bind_buffer_memory", err));
            }
            return Ok(BufferAlloc {
                buffer,
                memory,
                size,
                slab: Some(block),
                memory_bytes: 0,
            });
        }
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
        self.record_device_alloc(requirements.size);
        Ok(BufferAlloc {
            buffer,
            memory,
            size,
            slab: None,
            memory_bytes: requirements.size,
        })
    }

    /// Libera um buffer de dispositivo e a memória associada (dedicada ou
    /// subfaixa de laje).
    pub(crate) fn release_alloc(&mut self, alloc: BufferAlloc) {
        let memory_bytes = alloc.memory_bytes;
        release_alloc(&self.device, &mut self.slabs, alloc);
        if memory_bytes > 0 {
            self.record_device_free(memory_bytes);
        }
    }

    // Soma uma alocação real de memória de dispositivo e atualiza o pico.
    pub(crate) fn record_device_alloc(&mut self, bytes: u64) {
        self.metrics.device_memory_bytes = self.metrics.device_memory_bytes.saturating_add(bytes);
        self.metrics.peak_device_memory_bytes = self
            .metrics
            .peak_device_memory_bytes
            .max(self.metrics.device_memory_bytes);
    }

    // Subtrai memória de dispositivo dedicada liberada (lajes não encolhem).
    pub(crate) fn record_device_free(&mut self, bytes: u64) {
        self.metrics.device_memory_bytes = self.metrics.device_memory_bytes.saturating_sub(bytes);
    }

    /// Obtém um buffer temporário do dispositivo, reutilizando o menor buffer
    /// livre do pool que comporte `size` ou alocando um novo.
    ///
    /// Apenas alocações novas incrementam `buffers_allocated`,
    /// `buffer_bytes_allocated` e `live_bytes`.
    pub(crate) fn create_temp(
        &mut self,
        op: &'static str,
        size: u64,
    ) -> Result<BufferAlloc, BackendError> {
        let size = padded_size(size);
        if size > self.max_storage_buffer_range {
            return Err(exec_error(
                op,
                format!(
                    "buffer de {size} bytes excede o limite do dispositivo ({})",
                    self.max_storage_buffer_range
                ),
            ));
        }
        let best = self
            .temp_pool
            .iter()
            .enumerate()
            .filter(|(_, alloc)| alloc.size >= size)
            .min_by_key(|(_, alloc)| alloc.size)
            .map(|(index, _)| index);
        if let Some(index) = best {
            let alloc = self.temp_pool.swap_remove(index);
            self.temp_pool_bytes = self.temp_pool_bytes.saturating_sub(alloc.size);
            self.metrics.peak_live_buffer_bytes =
                self.metrics.peak_live_buffer_bytes.max(self.live_bytes);
            return Ok(alloc);
        }
        let alloc = self
            .allocate_device_raw(size)
            .map_err(|err| exec_error(op, err.to_string()))?;
        self.metrics.buffers_allocated = self.metrics.buffers_allocated.saturating_add(1);
        self.metrics.buffer_bytes_allocated =
            self.metrics.buffer_bytes_allocated.saturating_add(size);
        self.live_bytes = self.live_bytes.saturating_add(size);
        self.metrics.peak_live_buffer_bytes =
            self.metrics.peak_live_buffer_bytes.max(self.live_bytes);
        Ok(alloc)
    }

    /// Aloca um buffer persistente (fora do pool temporário) e contabiliza
    /// a alocação nas métricas de memória vivas.
    pub(crate) fn allocate_persistent(
        &mut self,
        op: &'static str,
        size: u64,
    ) -> Result<BufferAlloc, BackendError> {
        let size = padded_size(size);
        if size > self.max_storage_buffer_range {
            return Err(exec_error(
                op,
                format!(
                    "buffer de {size} bytes excede o limite do dispositivo ({})",
                    self.max_storage_buffer_range
                ),
            ));
        }
        let alloc = self
            .allocate_device_raw(size)
            .map_err(|err| exec_error(op, err.to_string()))?;
        self.metrics.buffers_allocated = self.metrics.buffers_allocated.saturating_add(1);
        self.metrics.buffer_bytes_allocated =
            self.metrics.buffer_bytes_allocated.saturating_add(size);
        self.live_bytes = self.live_bytes.saturating_add(size);
        self.metrics.peak_live_buffer_bytes =
            self.metrics.peak_live_buffer_bytes.max(self.live_bytes);
        Ok(alloc)
    }

    /// Devolve um buffer temporário ao pool ou o destrói se exceder o limite.
    pub(crate) fn release_temp(&mut self, alloc: BufferAlloc) {
        let size = alloc.size;
        if self.temp_pool_bytes.saturating_add(size) <= TEMP_POOL_LIMIT_BYTES {
            self.temp_pool_bytes = self.temp_pool_bytes.saturating_add(size);
            self.temp_pool.push(alloc);
            return;
        }
        self.release_alloc(alloc);
        self.live_bytes = self.live_bytes.saturating_sub(size);
    }

    /// Resolve um peso somente leitura, reutilizando o cache persistente quando
    /// o identificador de conteúdo já foi enviado antes.
    ///
    /// Retorna o handle do buffer e o tamanho alinhado. Contabiliza acertos,
    /// misses e remoções por orçamento; apenas misses somam bytes enviados.
    /// Em um miss, o peso é copiado para memória do dispositivo via staging
    /// e a cópia é submetida antes do retorno.
    pub(crate) fn resolve_weight(
        &mut self,
        op: &'static str,
        tensor: &Tensor,
    ) -> Result<(vk::Buffer, u64), BackendError> {
        let key = (tensor.content_id(), crate::cache::LAYOUT_RAW);
        if let Some(found) = self.weight_cache.get(key) {
            self.metrics.weight_cache_hits = self.metrics.weight_cache_hits.saturating_add(1);
            self.metrics.weight_cache_bytes = self.weight_cache.bytes();
            return Ok(found);
        }
        self.metrics.weight_cache_misses = self.metrics.weight_cache_misses.saturating_add(1);
        let bytes = match tensor.as_bytes() {
            Some(raw) => std::borrow::Cow::Borrowed(raw),
            None => std::borrow::Cow::Owned(crate::host::dense_to_f32_bytes(tensor)),
        };
        let size = padded_size(bytes.len() as u64);
        if size > self.max_storage_buffer_range {
            return Err(exec_error(
                op,
                format!(
                    "peso de {size} bytes excede o limite do dispositivo ({})",
                    self.max_storage_buffer_range
                ),
            ));
        }
        let alloc = self
            .allocate_device_raw(size)
            .map_err(|err| exec_error(op, err.to_string()))?;
        if let Err(err) = self.upload_weight(op, &bytes, alloc.buffer, size) {
            self.release_alloc(alloc);
            return Err(err);
        }
        self.metrics.upload_bytes = self.metrics.upload_bytes.saturating_add(bytes.len() as u64);
        let handle = alloc.buffer;
        let (evicted, freed) = self
            .weight_cache
            .insert(&self.device, &mut self.slabs, key, alloc);
        if freed > 0 {
            self.record_device_free(freed);
        }
        self.metrics.weight_cache_evictions =
            self.metrics.weight_cache_evictions.saturating_add(evicted);
        self.metrics.weight_cache_bytes = self.weight_cache.bytes();
        Ok((handle, size))
    }

    /// Resolve um peso Q8_0 no layout de planos consumido por `mat_mul_q8_0`
    /// (ver [`crate::q8_0_layout`]).
    ///
    /// Pesos de outros formatos seguem [`Self::resolve_weight`] sem conversão.
    /// O cache guarda o layout de planos sob uma chave própria, separada do
    /// layout bruto usado por embedding e pelos shaders genéricos. Em um miss
    /// o reempacotamento acontece no host, uma única vez por peso.
    ///
    /// Retorna o buffer e o tamanho alocado; erros: forma inválida para Q8_0
    /// ou falha de alocação/transferência.
    pub(crate) fn resolve_weight_q8_0_planes(
        &mut self,
        op: &'static str,
        tensor: &Tensor,
    ) -> Result<(vk::Buffer, u64), BackendError> {
        if tensor.dtype() != lobster_core_tensor::DType::Q8_0 {
            return self.resolve_weight(op, tensor);
        }
        let key = (tensor.content_id(), crate::cache::LAYOUT_Q8_0_PLANES);
        if let Some(found) = self.weight_cache.get(key) {
            self.metrics.weight_cache_hits = self.metrics.weight_cache_hits.saturating_add(1);
            self.metrics.weight_cache_bytes = self.weight_cache.bytes();
            return Ok(found);
        }
        let dims = tensor.shape().dims();
        let (rows, cols) = match dims {
            [rows, cols] => (*rows, *cols),
            _ => {
                return Err(exec_error(
                    op,
                    "peso Q8_0 precisa ser uma matriz 2D".to_owned(),
                ));
            }
        };
        let chunks = cols / crate::q8_0_layout::BLOCK_VALUES;
        let raw = tensor
            .as_bytes()
            .ok_or_else(|| exec_error(op, "peso Q8_0 sem bytes acessíveis".to_owned()))?;
        if cols % crate::q8_0_layout::BLOCK_VALUES != 0 {
            return Err(exec_error(
                op,
                format!("colunas ({cols}) não são múltiplas de 32 no peso Q8_0"),
            ));
        }
        let packed = crate::q8_0_layout::pack(raw, rows, chunks)
            .ok_or_else(|| exec_error(op, "bytes do peso Q8_0 inconsistentes".to_owned()))?;
        self.metrics.weight_cache_misses = self.metrics.weight_cache_misses.saturating_add(1);
        let size = padded_size(packed.len() as u64);
        if size > self.max_storage_buffer_range {
            return Err(exec_error(
                op,
                format!(
                    "peso de {size} bytes excede o limite do dispositivo ({})",
                    self.max_storage_buffer_range
                ),
            ));
        }
        let alloc = self
            .allocate_device_raw(size)
            .map_err(|err| exec_error(op, err.to_string()))?;
        if let Err(err) = self.upload_weight(op, &packed, alloc.buffer, size) {
            self.release_alloc(alloc);
            return Err(err);
        }
        self.metrics.upload_bytes = self
            .metrics
            .upload_bytes
            .saturating_add(packed.len() as u64);
        let handle = alloc.buffer;
        let (evicted, freed) = self
            .weight_cache
            .insert(&self.device, &mut self.slabs, key, alloc);
        if freed > 0 {
            self.record_device_free(freed);
        }
        self.metrics.weight_cache_evictions =
            self.metrics.weight_cache_evictions.saturating_add(evicted);
        self.metrics.weight_cache_bytes = self.weight_cache.bytes();
        Ok((handle, size))
    }
}

/// Destrói `buffer` e `memory` criados por `device`.
///
/// # Safety
///
/// Ambos os handles precisam ter sido criados por `device` e não podem estar
/// em uso por nenhuma submissão pendente.
pub(crate) unsafe fn destroy_raw(
    device: &ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
) {
    // SAFETY: garantido pelo contrato do chamador.
    unsafe {
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
    }
}

/// Destrói um buffer de dispositivo e libera sua memória dedicada ou a
/// subfaixa ocupada na laje.
pub(crate) fn release_alloc(device: &ash::Device, slabs: &mut SlabPool, alloc: BufferAlloc) {
    // SAFETY: o buffer foi criado por `device` e o fence de cada operação é
    // aguardado antes da liberação.
    unsafe { device.destroy_buffer(alloc.buffer, None) };
    match alloc.slab {
        Some(block) => slabs.free(block),
        // SAFETY: a memória foi criada por `device` junto com este buffer.
        None => unsafe { device.free_memory(alloc.memory, None) },
    }
}

/// Arredonda `size` para múltiplo de 4 bytes, com mínimo de 4 bytes, para que
/// acessos `u32` no shader (inclusive em buffers de bytes) fiquem alinhados.
pub(crate) fn padded_size(size: u64) -> u64 {
    let rounded = size.div_ceil(4).saturating_mul(4);
    rounded.max(4)
}

/// Escolhe o primeiro tipo de memória compatível com `type_bits` e `flags`.
///
/// Retorna o índice do tipo e se ele é `HOST_COHERENT`.
pub(crate) fn find_memory_type(
    properties: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<(u32, bool)> {
    for index in 0..properties.memory_type_count as usize {
        let memory_type = properties.memory_types[index];
        if (type_bits & (1u32 << index)) != 0 && memory_type.property_flags.contains(flags) {
            let coherent = memory_type
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            return Some((index as u32, coherent));
        }
    }
    None
}

fn device_error(context: &str, result: vk::Result) -> VulkanError {
    VulkanError::Device(format!("{context}: {result:?}"))
}

pub(crate) fn exec_error(op: &'static str, detail: String) -> BackendError {
    BackendError::ExecutionFailed { op, detail }
}

/// Converte uma duração em nanossegundos saturando em `u64::MAX`.
pub(crate) fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}
