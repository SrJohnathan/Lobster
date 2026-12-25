//! Submissão assíncrona de várias cópias staging → destinos distintos.

use ash::vk;
use lobster_core_backend::BackendError;

use crate::device::Context;
use crate::memory::exec_error;
use crate::transfer::StagingAlloc;

/// Região de uma cópia em lote staging → buffer de destino.
pub(crate) struct CopyJob {
    pub(crate) staging_offset: u64,
    pub(crate) target: vk::Buffer,
    pub(crate) target_offset: u64,
    pub(crate) size: u64,
}

impl Context {
    /// Grava várias cópias staging → destinos distintos em um único command
    /// buffer e as submete em `fence`, sem aguardar a conclusão.
    pub(crate) fn submit_copies_async(
        &self,
        op: &'static str,
        command_buffer: vk::CommandBuffer,
        fence: vk::Fence,
        staging: &StagingAlloc,
        jobs: &[CopyJob],
    ) -> Result<(), BackendError> {
        for job in jobs {
            let fits = job
                .staging_offset
                .checked_add(job.size)
                .is_some_and(|end| end <= staging.size)
                && job.size > 0
                && job.size % 4 == 0
                && job.target_offset % 4 == 0;
            if !fits {
                return Err(exec_error(
                    op,
                    "cópia em lote com região inválida ou fora do staging".to_owned(),
                ));
            }
        }
        // SAFETY: `command_buffer` e `fence` são exclusivos desta submissão
        // (contexto serializado por mutex); os buffers foram criados por
        // `self.device` e cada região foi validada dentro do staging.
        unsafe {
            self.device
                .reset_command_buffer(command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|err| exec_error(op, format!("reset_command_buffer: {err:?}")))?;
            self.device
                .begin_command_buffer(command_buffer, &vk::CommandBufferBeginInfo::default())
                .map_err(|err| exec_error(op, format!("begin_command_buffer: {err:?}")))?;
            for job in jobs {
                let region = vk::BufferCopy::default()
                    .src_offset(job.staging_offset)
                    .dst_offset(job.target_offset)
                    .size(job.size);
                self.device.cmd_copy_buffer(
                    command_buffer,
                    staging.buffer,
                    job.target,
                    std::slice::from_ref(&region),
                );
            }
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
