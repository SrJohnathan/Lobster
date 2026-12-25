//! Upload de dados host → dispositivo por staging, com pipeline em blocos.
//!
//! O envio simples usa uma submissão síncrona. Pesos grandes são divididos em
//! blocos de 4 MiB e enviados com dois stagings, dois command buffers e duas
//! fences alternadas: enquanto a GPU copia o bloco anterior, o host escreve o
//! próximo, sobrepondo a cópia da CPU com a transferência Vulkan.

use ash::vk;
use lobster_core_backend::BackendError;

use crate::device::Context;
use crate::memory::exec_error;
use crate::transfer::StagingAlloc;

/// Tamanho de cada bloco do upload em pipeline (4 MiB).
pub(crate) const UPLOAD_CHUNK_BYTES: u64 = 4 << 20;

/// Dados de uma cópia assíncrona de staging para o buffer de destino.
struct CopyRequest<'a> {
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    staging: &'a StagingAlloc,
    target: vk::Buffer,
    target_offset: u64,
    size: u64,
}

impl Context {
    /// Envia `bytes` (com padding já incluído em `size`) para `target`.
    ///
    /// Usa uma única cópia quando o tamanho cabe em um bloco e pipeline com
    /// sobreposição host/GPU para pesos maiores. Em caso de erro, aguarda
    /// qualquer cópia já submetida antes de devolver o staging ao pool.
    pub(crate) fn upload_weight(
        &mut self,
        op: &'static str,
        bytes: &[u8],
        target: vk::Buffer,
        size: u64,
    ) -> Result<(), BackendError> {
        if size <= UPLOAD_CHUNK_BYTES {
            let staging = self.create_staging(op, size)?;
            let result = self
                .write_staging_regions(op, &staging, &[(0, size, bytes)])
                .and_then(|()| self.submit_upload_copy(op, &staging, target, size));
            self.release_staging(staging);
            return result;
        }
        self.upload_pipelined(op, bytes, target, size)
    }

    /// Copia `staging -> target` em uma submissão síncrona própria.
    ///
    /// A barreira final deixa a escrita visível para leituras de shader em
    /// submissões seguintes na mesma fila.
    pub(crate) fn submit_upload_copy(
        &self,
        op: &'static str,
        staging: &StagingAlloc,
        target: vk::Buffer,
        size: u64,
    ) -> Result<(), BackendError> {
        self.submit_copy_async(
            op,
            &CopyRequest {
                command_buffer: self.command_buffer,
                fence: self.fence,
                staging,
                target,
                target_offset: 0,
                size,
            },
        )?;
        self.wait_fence(op, self.fence)
    }

    /// Executa o upload em blocos alternando dois stagings e duas fences.
    fn upload_pipelined(
        &mut self,
        op: &'static str,
        bytes: &[u8],
        target: vk::Buffer,
        size: u64,
    ) -> Result<(), BackendError> {
        let first = self.create_staging(op, UPLOAD_CHUNK_BYTES)?;
        let second = match self.create_staging(op, UPLOAD_CHUNK_BYTES) {
            Ok(staging) => staging,
            Err(err) => {
                self.release_staging(first);
                return Err(err);
            }
        };
        let stagings = [first, second];
        let command_buffers = [self.command_buffer, self.copy_command_buffer];
        let fences = [self.fence, self.copy_fence];
        let mut pending = [false, false];
        let mut failure: Option<BackendError> = None;
        let mut offset = 0u64;
        let mut block = 0usize;
        while offset < size {
            let slot = block % 2;
            if pending[slot] {
                if let Err(err) = self.wait_fence(op, fences[slot]) {
                    failure = Some(err);
                    break;
                }
                pending[slot] = false;
            }
            let copy_size = (size - offset).min(UPLOAD_CHUNK_BYTES);
            let start = offset as usize;
            let end = (offset + copy_size).min(bytes.len() as u64) as usize;
            let data: &[u8] = if start < bytes.len() {
                &bytes[start..end]
            } else {
                &[]
            };
            if let Err(err) =
                self.write_staging_regions(op, &stagings[slot], &[(0, copy_size, data)])
            {
                failure = Some(err);
                break;
            }
            let request = CopyRequest {
                command_buffer: command_buffers[slot],
                fence: fences[slot],
                staging: &stagings[slot],
                target,
                target_offset: offset,
                size: copy_size,
            };
            if let Err(err) = self.submit_copy_async(op, &request) {
                failure = Some(err);
                break;
            }
            pending[slot] = true;
            offset += copy_size;
            block += 1;
        }
        for (slot, is_pending) in pending.iter().enumerate() {
            if *is_pending
                && let Err(err) = self.wait_fence(op, fences[slot])
                && failure.is_none()
            {
                failure = Some(err);
            }
        }
        let [a, b] = stagings;
        self.release_staging(a);
        self.release_staging(b);
        match failure {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Grava a cópia de um bloco em `command_buffer` e a submete em `fence`
    /// sem aguardar a conclusão.
    fn submit_copy_async(
        &self,
        op: &'static str,
        request: &CopyRequest<'_>,
    ) -> Result<(), BackendError> {
        let command_buffer = request.command_buffer;
        let fence = request.fence;
        let size = request.size;
        if size == 0
            || size % 4 != 0
            || request.target_offset % 4 != 0
            || size > request.staging.size
        {
            return Err(exec_error(
                op,
                "cópia de upload com tamanho ou offset inválido".to_owned(),
            ));
        }
        // SAFETY: `command_buffer` e `fence` são exclusivos desta submissão
        // (contexto serializado por mutex); os buffers foram criados por
        // `self.device` e a região validada cabe em staging e no destino.
        unsafe {
            self.device
                .reset_command_buffer(command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|err| exec_error(op, format!("reset_command_buffer: {err:?}")))?;
            self.device
                .begin_command_buffer(command_buffer, &vk::CommandBufferBeginInfo::default())
                .map_err(|err| exec_error(op, format!("begin_command_buffer: {err:?}")))?;
            let region = vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(request.target_offset)
                .size(size);
            self.device.cmd_copy_buffer(
                command_buffer,
                request.staging.buffer,
                request.target,
                std::slice::from_ref(&region),
            );
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            self.device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&barrier),
                &[],
                &[],
            );
            self.device
                .end_command_buffer(command_buffer)
                .map_err(|err| exec_error(op, format!("end_command_buffer: {err:?}")))?;
            self.device
                .reset_fences(std::slice::from_ref(&fence))
                .map_err(|err| exec_error(op, format!("reset_fences: {err:?}")))?;
            let submit =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command_buffer));
            self.device
                .queue_submit(self.queue, std::slice::from_ref(&submit), fence)
                .map_err(|err| exec_error(op, format!("queue_submit: {err:?}")))?;
        }
        Ok(())
    }
}
