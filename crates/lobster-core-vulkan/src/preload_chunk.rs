//! Envio em blocos de pesos já alocados para o dispositivo.
//!
//! Os pesos pendentes são copiados em blocos de 16 MiB usando dois stagings e
//! duas fences alternadas, sobrepondo a cópia host (incluindo page faults do
//! mmap) com a cópia Vulkan.

use std::borrow::Cow;

use ash::vk;
use lobster_core_backend::BackendError;

use crate::cache::WeightKey;
use crate::device::Context;
use crate::memory::{BufferAlloc, exec_error, padded_size};
use crate::transfer::StagingAlloc;
use crate::upload_batch::CopyJob;

/// Tamanho de cada bloco do upload em lote (16 MiB).
pub(crate) const PRELOAD_CHUNK_BYTES: u64 = 16 << 20;

/// Peso alocado e aguardando envio para o dispositivo.
pub(crate) struct PendingWeight<'a> {
    pub(crate) key: WeightKey,
    pub(crate) alloc: BufferAlloc,
    pub(crate) bytes: Cow<'a, [u8]>,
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

/// Envia todos os pesos pendentes para os buffers já alocados.
///
/// Em caso de erro os stagings são devolvidos e os buffers alocados ficam com
/// o chamador (que os libera).
pub(crate) fn upload_pending(
    context: &mut Context,
    op: &'static str,
    pending: &[PendingWeight<'_>],
) -> Result<(), BackendError> {
    if pending.is_empty() {
        return Ok(());
    }
    let mut uploader = ChunkUploader::new(context, op)?;
    let mut chunk_used = 0u64;
    let mut regions: Vec<(u64, u64, &[u8])> = Vec::new();
    let mut jobs: Vec<CopyJob> = Vec::new();
    let mut failure: Option<BackendError> = None;
    'weights: for weight in pending {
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
    match failure {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Erro de peso grande demais para um único buffer de armazenamento.
pub(crate) fn too_large(op: &'static str, size: u64, limit: u64) -> BackendError {
    exec_error(
        op,
        format!("peso de {size} bytes excede o limite do dispositivo ({limit})"),
    )
}
