//! Pré-carga em lote de pesos no cache Vulkan.
//!
//! Os pesos são alocados em buffers do dispositivo e enviados em blocos de
//! 16 MiB usando dois stagings e duas fences alternadas, sobrepondo a cópia
//! host (incluindo page faults do mmap) com a cópia Vulkan.

use std::borrow::Cow;
use std::collections::HashSet;

use ash::vk;
use lobster_core_backend::BackendError;
use lobster_core_tensor::Tensor;

use crate::device::Context;
use crate::host::dense_to_f32_bytes;
use crate::memory::{BufferAlloc, exec_error, padded_size, release_alloc};
use crate::slab::SlabPool;
use crate::transfer::StagingAlloc;
use crate::upload_batch::CopyJob;

/// Tamanho de cada bloco do upload em lote (16 MiB).
pub(crate) const PRELOAD_CHUNK_BYTES: u64 = 16 << 20;

/// Peso alocado e aguardando envio para o dispositivo.
struct PendingWeight<'a> {
    key: u64,
    alloc: BufferAlloc,
    bytes: Cow<'a, [u8]>,
}

/// Estado de upload em pipeline com dois stagings/fences alternados.
struct ChunkUploader<'a> {
    context: &'a mut Context,
    op: &'static str,
    stagings: [StagingAlloc; 2],
    command_buffers: [vk::CommandBuffer; 2],
    fences: [vk::Fence; 2],
    pending: [bool; 2],
    slot: usize,
}

impl<'a> ChunkUploader<'a> {
    /// Cria os dois stagings e captura os handles de submissão do contexto.
    fn new(context: &'a mut Context, op: &'static str) -> Result<Self, BackendError> {
        let first = context.create_staging(op, PRELOAD_CHUNK_BYTES)?;
        let second = match context.create_staging(op, PRELOAD_CHUNK_BYTES) {
            Ok(staging) => staging,
            Err(err) => {
                context.release_staging(first);
                return Err(err);
            }
        };
        let command_buffers = [context.command_buffer, context.copy_command_buffer];
        let fences = [context.fence, context.copy_fence];
        Ok(Self {
            context,
            op,
            stagings: [first, second],
            command_buffers,
            fences,
            pending: [false, false],
            slot: 0,
        })
    }

    /// Envia um bloco: espera a fence do slot, escreve o staging e submete.
    fn flush(
        &mut self,
        regions: &[(u64, u64, &[u8])],
        jobs: &[CopyJob],
    ) -> Result<(), BackendError> {
        let slot = self.slot;
        if self.pending[slot] {
            self.context.wait_fence(self.op, self.fences[slot])?;
            self.pending[slot] = false;
        }
        self.context
            .write_staging_regions(self.op, &self.stagings[slot], regions)?;
        self.context.submit_copies_async(
            self.op,
            self.command_buffers[slot],
            self.fences[slot],
            &self.stagings[slot],
            jobs,
        )?;
        self.pending[slot] = true;
        self.slot ^= 1;
        Ok(())
    }

    /// Aguarda as fences pendentes e devolve os dois stagings ao pool.
    fn finish(self) -> Result<(), BackendError> {
        let mut failure: Option<BackendError> = None;
        for slot in 0..2 {
            if self.pending[slot]
                && let Err(err) = self.context.wait_fence(self.op, self.fences[slot])
                && failure.is_none()
            {
                failure = Some(err);
            }
        }
        let [first, second] = self.stagings;
        self.context.release_staging(first);
        self.context.release_staging(second);
        match failure {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl Context {
    /// Ajusta o orçamento automático do cache para caber todos os pesos
    /// pré-carregados, limitado a 2/3 da memória `DEVICE_LOCAL` do dispositivo.
    ///
    /// Emite um aviso quando os pesos não cabem no orçamento efetivo, pois
    /// nesse caso eles serão reenviados durante a execução.
    fn adjust_auto_budget(&mut self, weights: &[&Tensor]) {
        let mut seen = HashSet::new();
        let mut total = 0u64;
        for &tensor in weights {
            if !seen.insert(tensor.content_id()) {
                continue;
            }
            let bytes = match tensor.as_bytes() {
                Some(raw) => raw.len() as u64,
                None => (tensor.len() as u64).saturating_mul(4),
            };
            total = total.saturating_add(padded_size(bytes));
        }
        let desired = crate::cache::desired_auto_budget(total, self.device_local_bytes);
        self.weight_cache.set_auto_budget(desired);
        if let Some(warning) = crate::cache::budget_warning(total, self.weight_cache.budget()) {
            eprintln!("{warning}");
        }
    }

    /// Envia em lote os pesos que ainda não estão no cache persistente.
    ///
    /// Duplicatas por `content_id` são enviadas uma única vez. Em caso de erro,
    /// todos os buffers alocados nesta chamada são liberados e o cache não é
    /// alterado.
    pub(crate) fn preload_weights<'a>(
        &mut self,
        weights: &'a [&'a Tensor],
    ) -> Result<(), BackendError> {
        const OP: &str = "preload_weights";
        self.weight_cache.start_operation();
        self.adjust_auto_budget(weights);
        let mut seen = HashSet::new();
        let mut pending: Vec<PendingWeight<'a>> = Vec::new();
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut uploaded = 0u64;
        for &tensor in weights {
            let key = tensor.content_id();
            if !seen.insert(key) {
                continue;
            }
            if self.weight_cache.get(key).is_some() {
                hits += 1;
                continue;
            }
            let bytes = match tensor.as_bytes() {
                Some(raw) => Cow::Borrowed(raw),
                None => Cow::Owned(dense_to_f32_bytes(tensor)),
            };
            let size = padded_size(bytes.len() as u64);
            if size > self.max_storage_buffer_range {
                release_pending(&self.device, &mut self.slabs, pending);
                return Err(exec_error(
                    OP,
                    format!(
                        "peso de {size} bytes excede o limite do dispositivo ({})",
                        self.max_storage_buffer_range
                    ),
                ));
            }
            let alloc = match self.allocate_device_raw(size) {
                Ok(alloc) => alloc,
                Err(err) => {
                    release_pending(&self.device, &mut self.slabs, pending);
                    return Err(exec_error(OP, err.to_string()));
                }
            };
            misses += 1;
            uploaded = uploaded.saturating_add(bytes.len() as u64);
            pending.push(PendingWeight { key, alloc, bytes });
        }
        if pending.is_empty() {
            self.metrics.weight_cache_hits = self.metrics.weight_cache_hits.saturating_add(hits);
            return Ok(());
        }

        let mut uploader = match ChunkUploader::new(self, OP) {
            Ok(uploader) => uploader,
            Err(err) => {
                release_pending(&self.device, &mut self.slabs, pending);
                return Err(err);
            }
        };
        let mut chunk_used = 0u64;
        let mut regions: Vec<(u64, u64, &[u8])> = Vec::new();
        let mut jobs: Vec<CopyJob> = Vec::new();
        let mut failure: Option<BackendError> = None;
        'weights: for weight in &pending {
            let total = padded_size(weight.bytes.len() as u64);
            let mut offset = 0u64;
            while offset < total {
                if chunk_used == PRELOAD_CHUNK_BYTES {
                    if let Err(err) = uploader.flush(&regions, &jobs) {
                        failure = Some(err);
                        break 'weights;
                    }
                    chunk_used = 0;
                    regions.clear();
                    jobs.clear();
                }
                let piece = (PRELOAD_CHUNK_BYTES - chunk_used).min(total - offset);
                let start = offset as usize;
                let end = ((offset + piece).min(weight.bytes.len() as u64)) as usize;
                let data: &[u8] = if start < weight.bytes.len() {
                    &weight.bytes[start..end]
                } else {
                    &[]
                };
                regions.push((chunk_used, piece, data));
                jobs.push(CopyJob {
                    staging_offset: chunk_used,
                    target: weight.alloc.buffer,
                    target_offset: offset,
                    size: piece,
                });
                chunk_used += piece;
                offset += piece;
            }
        }
        if failure.is_none()
            && chunk_used > 0
            && let Err(err) = uploader.flush(&regions, &jobs)
        {
            failure = Some(err);
        }
        if let Err(err) = uploader.finish()
            && failure.is_none()
        {
            failure = Some(err);
        }
        if let Some(err) = failure {
            let freed = release_pending(&self.device, &mut self.slabs, pending);
            if freed > 0 {
                self.record_device_free(freed);
            }
            return Err(err);
        }

        for weight in pending {
            let (evicted, freed) =
                self.weight_cache
                    .insert(&self.device, &mut self.slabs, weight.key, weight.alloc);
            if freed > 0 {
                self.record_device_free(freed);
            }
            self.metrics.weight_cache_evictions =
                self.metrics.weight_cache_evictions.saturating_add(evicted);
        }
        self.metrics.weight_cache_hits = self.metrics.weight_cache_hits.saturating_add(hits);
        self.metrics.weight_cache_misses = self.metrics.weight_cache_misses.saturating_add(misses);
        self.metrics.upload_bytes = self.metrics.upload_bytes.saturating_add(uploaded);
        self.metrics.weight_cache_bytes = self.weight_cache.bytes();
        Ok(())
    }
}

/// Libera todos os buffers de pesos pendentes após uma falha.
fn release_pending(
    device: &ash::Device,
    slabs: &mut SlabPool,
    pending: Vec<PendingWeight<'_>>,
) -> u64 {
    let mut freed = 0u64;
    for weight in pending {
        freed = freed.saturating_add(weight.alloc.memory_bytes);
        release_alloc(device, slabs, weight.alloc);
    }
    freed
}
