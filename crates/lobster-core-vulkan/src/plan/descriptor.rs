//! Barreiras, descritores e rastreamento de dependências do plano Vulkan.

use ash::vk;

use crate::device::Context;

/// Emite uma barreira de memória abrangendo computação e transferência.
///
/// Os acessos de escrita anteriores ficam visíveis para leituras e escritas
/// posteriores nos estágios de computação e transferência.
pub(super) fn full_barrier(context: &Context) {
    let memory = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE,
        );
    // SAFETY: o command buffer pertence ao contexto e está em gravação; a
    // barreira usa apenas flags de estágio/acesso válidas.
    unsafe {
        context.device.cmd_pipeline_barrier(
            context.plan_command_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&memory),
            &[],
            &[],
        );
    }
}

/// Atualiza um conjunto de descritores com os buffers de um despacho.
///
/// Escreve todos os bindings do layout (parâmetros + operandos); slots não
/// usados apontam para o buffer fictício preenchido pelo chamador.
pub(super) fn update_descriptors(
    context: &Context,
    set: vk::DescriptorSet,
    params_buffer: vk::Buffer,
    params_offset: u64,
    buffers: [vk::Buffer; crate::shader::ShaderKind::OPERAND_SLOTS],
    sizes: [u64; crate::shader::ShaderKind::OPERAND_SLOTS],
) {
    let mut descriptor_buffers =
        [vk::DescriptorBufferInfo::default(); crate::shader::ShaderKind::BINDING_COUNT];
    descriptor_buffers[0] = vk::DescriptorBufferInfo::default()
        .buffer(params_buffer)
        .offset(params_offset)
        .range(64);
    for (slot, info) in descriptor_buffers[1..].iter_mut().enumerate() {
        *info = vk::DescriptorBufferInfo::default()
            .buffer(buffers[slot])
            .offset(0)
            .range(sizes[slot]);
    }
    // Sem alocação por despacho (179 por token no decode): vetor em pilha.
    let writes: [vk::WriteDescriptorSet<'_>; crate::shader::ShaderKind::BINDING_COUNT] =
        std::array::from_fn(|binding| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&descriptor_buffers[binding]))
        });
    // SAFETY: os descritores referenciam buffers do plano, todos vivos até o
    // commit; o conjunto acabou de ser alocado do pool do plano.
    unsafe { context.device.update_descriptor_sets(&writes, &[]) };
}

/// Rastreia leituras e escritas desde a última barreira para emitir barreiras
/// apenas quando há dependência real (RAW, WAR ou WAW) entre comandos.
///
/// O rastreamento é conservador por buffer inteiro: qualquer sobreposição de
/// buffer entre comandos pendentes e o próximo comando gera barreira. O estado
/// começa forçado porque o primeiro despacho depende das cópias de upload.
pub(super) struct BarrierTracker {
    pending_reads: Vec<vk::Buffer>,
    pending_writes: Vec<vk::Buffer>,
    forced: bool,
    emitted: u64,
}

impl BarrierTracker {
    /// Cria um rastreador com barreira inicial obrigatória.
    pub(super) fn new() -> Self {
        Self {
            pending_reads: Vec::new(),
            pending_writes: Vec::new(),
            forced: true,
            emitted: 0,
        }
    }

    /// Quantidade de barreiras emitidas até agora.
    pub(super) fn emitted(&self) -> u64 {
        self.emitted
    }

    /// Indica se há conflito entre `reads`/`writes` e os acessos pendentes.
    fn conflicts(&self, reads: &[vk::Buffer], writes: &[vk::Buffer]) -> bool {
        if self.forced {
            return true;
        }
        let any_in =
            |set: &[vk::Buffer], items: &[vk::Buffer]| items.iter().any(|item| set.contains(item));
        any_in(&self.pending_writes, reads)
            || any_in(&self.pending_writes, writes)
            || any_in(&self.pending_reads, writes)
    }

    /// Emite a barreira completa se houver conflito e limpa os pendentes.
    fn barrier_if_conflict(
        &mut self,
        context: &Context,
        reads: &[vk::Buffer],
        writes: &[vk::Buffer],
    ) {
        if self.conflicts(reads, writes) {
            full_barrier(context);
            self.pending_reads.clear();
            self.pending_writes.clear();
            self.forced = false;
            self.emitted += 1;
        }
    }

    /// Registra os acessos de um comando já gravado no command buffer.
    fn record(&mut self, reads: &[vk::Buffer], writes: &[vk::Buffer]) {
        for &buffer in reads {
            if !self.pending_reads.contains(&buffer) {
                self.pending_reads.push(buffer);
            }
        }
        for &buffer in writes {
            if !self.pending_writes.contains(&buffer) {
                self.pending_writes.push(buffer);
            }
        }
    }

    /// Barreira e registro para um despacho de computação.
    pub(super) fn dispatch(
        &mut self,
        context: &Context,
        reads: &[vk::Buffer],
        writes: &[vk::Buffer],
    ) {
        self.barrier_if_conflict(context, reads, writes);
        self.record(reads, writes);
    }

    /// Barreira e registro para uma cópia entre buffers do dispositivo.
    pub(super) fn copy(&mut self, context: &Context, source: vk::Buffer, target: vk::Buffer) {
        self.barrier_if_conflict(context, &[source], &[target]);
        self.record(&[source], &[target]);
    }
}
