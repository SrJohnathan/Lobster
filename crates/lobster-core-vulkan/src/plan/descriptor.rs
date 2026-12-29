//! Barreiras, descritores e rastreamento de dependências do plano Vulkan.

use ash::vk;

use crate::device::Context;

/// Emite barreiras de memória apenas para os buffers informados.
///
/// Mesmo par de estágios e máscaras de acesso da barreira global, mas sem
/// drenar acessos a buffers não relacionados: escritas anteriores (shader
/// ou transferência) ficam visíveis para leituras/escritas posteriores nos
/// estágios de computação e transferência somente nos buffers listados.
pub(super) fn buffer_barriers(context: &Context, buffers: &[vk::Buffer]) {
    if buffers.is_empty() {
        return;
    }
    let barriers: Vec<vk::BufferMemoryBarrier<'_>> = buffers
        .iter()
        .map(|&buffer| {
            vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE,
                )
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)
        })
        .collect();
    // SAFETY: o command buffer pertence ao contexto e está em gravação; os
    // buffers são acessos pendentes do próprio plano, dentro de seus tamanhos.
    unsafe {
        context.device.cmd_pipeline_barrier(
            context.plan_command_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &barriers,
            &[],
        );
    }
}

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

    /// Buffers em conflito entre `reads`/`writes` e os acessos pendentes.
    ///
    /// Conflito = escrita pendente lida/reescrita (RAW/WAW) ou leitura
    /// pendente sobrescrita (WAR). Vazio quando o comando é independente.
    /// O conjunto é subconjunto dos slots do comando (no máximo 16), por
    /// isso cabe em vetor de pilha sem alocação por despacho.
    fn conflict_buffers(
        &self,
        reads: &[vk::Buffer],
        writes: &[vk::Buffer],
    ) -> ([vk::Buffer; 16], usize) {
        let mut buffers = [vk::Buffer::null(); 16];
        let mut count = 0usize;
        let mut push = |buffer: vk::Buffer| {
            if !buffers[..count].contains(&buffer) && count < buffers.len() {
                buffers[count] = buffer;
                count += 1;
            }
        };
        for &buffer in reads {
            if self.pending_writes.contains(&buffer) {
                push(buffer);
            }
        }
        for &buffer in writes {
            if self.pending_writes.contains(&buffer) || self.pending_reads.contains(&buffer) {
                push(buffer);
            }
        }
        (buffers, count)
    }

    /// Emite a barreira necessária se houver conflito e limpa os pendentes.
    ///
    /// A primeira barreira do commit é a global (cobre as cópias de upload,
    /// cujos destinos não são rastreados); as seguintes são por buffer,
    /// apenas para os buffers em conflito.
    fn barrier_if_conflict(
        &mut self,
        context: &Context,
        reads: &[vk::Buffer],
        writes: &[vk::Buffer],
    ) {
        if self.forced {
            full_barrier(context);
            self.pending_reads.clear();
            self.pending_writes.clear();
            self.forced = false;
            self.emitted += 1;
            return;
        }
        let (buffers, count) = self.conflict_buffers(reads, writes);
        if count > 0 {
            buffer_barriers(context, &buffers[..count]);
            self.pending_reads.clear();
            self.pending_writes.clear();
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
