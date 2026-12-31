//! Gravação de descritores e submissão do comando de computação Vulkan.
//!
//! Cada operação usa um único command buffer: cópias staging → dispositivo,
//! barreira de transição, dispatch, barreira de saída e cópias dispositivo →
//! staging, seguidas de submissão e espera do fence. O contexto é serializado
//! por mutex, então o pool de descritores e o fence podem ser reutilizados.

use ash::vk;
use lobster_core_backend::BackendError;

use crate::device::Context;
use crate::memory::exec_error;
use crate::shader::ShaderKind;

/// Cópia staging → buffer de dispositivo incluída no comando da operação.
pub(crate) struct UploadJob {
    pub(crate) staging_offset: u64,
    pub(crate) target: vk::Buffer,
    pub(crate) size: u64,
}

/// Cópia buffer de dispositivo → staging incluída no comando da operação.
pub(crate) struct ReadbackJob {
    pub(crate) staging_offset: u64,
    pub(crate) source: vk::Buffer,
    pub(crate) size: u64,
    pub(crate) slot: usize,
    pub(crate) logical_len: usize,
}

impl Context {
    /// Associa os buffers (parâmetros e até quatro operandos) ao conjunto de
    /// descritores persistente do contexto. Os demais bindings do layout
    /// apontam para o buffer fictício.
    pub(crate) fn update_descriptors(
        &self,
        params_buffer: vk::Buffer,
        buffers: [vk::Buffer; 4],
        sizes: [u64; 4],
    ) -> vk::DescriptorSet {
        let mut descriptor_buffers =
            [vk::DescriptorBufferInfo::default(); crate::shader::ShaderKind::BINDING_COUNT];
        descriptor_buffers[0] = vk::DescriptorBufferInfo::default()
            .buffer(params_buffer)
            .offset(0)
            .range(64);
        for (slot, info) in descriptor_buffers[1..].iter_mut().enumerate() {
            let (buffer, size) = if slot < 4 {
                (buffers[slot], sizes[slot])
            } else {
                (self.dummy_buffer, 4)
            };
            *info = vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(size);
        }
        let writes: Vec<vk::WriteDescriptorSet<'_>> = (0..crate::shader::ShaderKind::BINDING_COUNT)
            .map(|binding| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.descriptor_set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&descriptor_buffers[binding]))
            })
            .collect();
        // SAFETY: os descritores referenciam buffers válidos e a operação
        // anterior já aguardou o fence, então o conjunto não está em uso.
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        self.descriptor_set
    }

    /// Grava todas as cópias de entrada, o dispatch e as cópias de saída em um
    /// único command buffer e aguarda o fence.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_and_submit(
        &self,
        op: &'static str,
        shader: ShaderKind,
        groups: [u32; 3],
        do_dispatch: bool,
        descriptor_set: vk::DescriptorSet,
        upload_jobs: &[UploadJob],
        upload_staging: Option<vk::Buffer>,
        readback_jobs: &[ReadbackJob],
        readback_staging: Option<vk::Buffer>,
    ) -> Result<(), BackendError> {
        // SAFETY: o command buffer e o fence são exclusivos deste contexto
        // (mutex); todos os buffers são handles válidos e os tamanhos de cópia
        // são múltiplos de 4 e cabem nos buffers alocados.
        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|err| exec_error(op, format!("reset_command_buffer: {err:?}")))?;
            self.device
                .begin_command_buffer(self.command_buffer, &vk::CommandBufferBeginInfo::default())
                .map_err(|err| exec_error(op, format!("begin_command_buffer: {err:?}")))?;
            if let Some(staging) = upload_staging {
                for job in upload_jobs {
                    let region = vk::BufferCopy::default()
                        .src_offset(job.staging_offset)
                        .dst_offset(0)
                        .size(job.size);
                    self.device.cmd_copy_buffer(
                        self.command_buffer,
                        staging,
                        job.target,
                        std::slice::from_ref(&region),
                    );
                }
            }
            if do_dispatch {
                if upload_staging.is_some() {
                    let barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    self.device.cmd_pipeline_barrier(
                        self.command_buffer,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&barrier),
                        &[],
                        &[],
                    );
                }
                self.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipelines[shader.index()],
                );
                self.device.cmd_bind_descriptor_sets(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    std::slice::from_ref(&descriptor_set),
                    &[],
                );
                self.device
                    .cmd_dispatch(self.command_buffer, groups[0], groups[1], groups[2]);
                if readback_staging.is_some() {
                    let barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    self.device.cmd_pipeline_barrier(
                        self.command_buffer,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&barrier),
                        &[],
                        &[],
                    );
                }
            } else if upload_staging.is_some() && readback_staging.is_some() {
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&barrier),
                    &[],
                    &[],
                );
            }
            if let Some(staging) = readback_staging {
                for job in readback_jobs {
                    let region = vk::BufferCopy::default()
                        .src_offset(0)
                        .dst_offset(job.staging_offset)
                        .size(job.size);
                    self.device.cmd_copy_buffer(
                        self.command_buffer,
                        job.source,
                        staging,
                        std::slice::from_ref(&region),
                    );
                }
            }
            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|err| exec_error(op, format!("end_command_buffer: {err:?}")))?;
            let t_submit = std::time::Instant::now();
            self.device
                .reset_fences(std::slice::from_ref(&self.fence))
                .map_err(|err| exec_error(op, format!("reset_fences: {err:?}")))?;
            let submit = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&self.command_buffer));
            self.device
                .queue_submit(self.queue, std::slice::from_ref(&submit), self.fence)
                .map_err(|err| exec_error(op, format!("queue_submit: {err:?}")))?;
            let t_wait = std::time::Instant::now();
            self.wait_fence(op, self.fence)?;
            if crate::profile::enabled() {
                let now = std::time::Instant::now();
                crate::profile::line(format_args!(
                    "{} submit={:.1}us wait={:.1}us",
                    op,
                    (t_wait - t_submit).as_secs_f64() * 1e6,
                    (now - t_wait).as_secs_f64() * 1e6
                ));
            }
        }
        Ok(())
    }

    /// Aguarda a sinalização de `fence`, consultando o status em modo de
    /// espera ativa por um intervalo curto antes de recorrer à espera bloqueante.
    ///
    /// A espera ativa reduz a latência típica de operações pequenas; o limite
    /// de tempo (e não de giros) acompanha a duração real dos kernels: os
    /// commits do Qwen4 levam ~1 ms e o limite de 200 mil giros expirava antes,
    /// caindo na espera bloqueante (~1,5 ms de latência extra por commit).
    /// O limite evita consumo indefinido de CPU quando a GPU demora.
    pub(crate) fn wait_fence(
        &self,
        op: &'static str,
        fence: vk::Fence,
    ) -> Result<(), BackendError> {
        let limite = fence_spin_limit();
        let inicio = std::time::Instant::now();
        let mut giros = 0u32;
        loop {
            // SAFETY: `fence` foi criado por `self.device` e pertence a este
            // contexto; a consulta de status não altera o estado do fence.
            match unsafe { self.device.get_fence_status(fence) } {
                Ok(true) => return Ok(()),
                Ok(false) if giros & 0x3f != 0 || inicio.elapsed() < limite => {
                    std::hint::spin_loop();
                    giros = giros.wrapping_add(1);
                }
                Ok(false) => {
                    // SAFETY: `fence` é um handle válido e a espera bloqueante
                    // é a alternativa segura quando o giro atinge o limite.
                    return unsafe {
                        self.device
                            .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)
                    }
                    .map_err(|err| exec_error(op, format!("wait_for_fences: {err:?}")));
                }
                Err(err) => {
                    return Err(exec_error(op, format!("get_fence_status: {err:?}")));
                }
            }
        }
    }
}

/// Limite de espera ativa no fence antes de recorrer à espera bloqueante.
///
/// `LOBSTER_VULKAN_SPIN_MS` sobrepõe o padrão (5 ms).
fn fence_spin_limit() -> std::time::Duration {
    static LIMITE: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *LIMITE.get_or_init(|| {
        let ms = std::env::var("LOBSTER_VULKAN_SPIN_MS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| *v >= 0.0)
            .unwrap_or(5.0);
        std::time::Duration::from_secs_f64(ms / 1000.0)
    })
}
