//! Despacho síncrono de um shader de computação com parâmetros e até quatro
//! buffers temporários.
//!
//! O fluxo medido separa três fases: upload (parâmetros e operandos), despacho
//! (alocação de readback, gravação do comando, submissão e espera do
//! dispositivo) e download (mapeamento e leitura das saídas produzidas).

use std::time::Instant;

use lobster_core_backend::BackendError;
use wgpu::{
    BindGroupDescriptor, BindGroupEntry, BindingResource, BufferBinding, BufferSize, BufferUsages,
    CommandEncoderDescriptor, ComputePassDescriptor,
};

use crate::device::{Context, WgpuBackend};
use crate::memory::{TempBuffer, elapsed_ns};
use crate::metrics::Slot;
use crate::shader::ShaderKind;

impl WgpuBackend {
    /// Executa um shader com parâmetros e até quatro buffers.
    ///
    /// Retorna, para cada posição, os bytes das saídas (`Write`/`ReadWrite`);
    /// posições de entrada ou vazias retornam vetor vazio. Atualiza as
    /// métricas de transferência, alocação, despacho e tempo total quando a
    /// operação termina sem erro.
    pub(crate) fn execute(
        &self,
        op: &'static str,
        shader: ShaderKind,
        groups: [u32; 3],
        params: [u32; 16],
        slots: [Slot<'_>; 4],
    ) -> Result<[Vec<u8>; 4], BackendError> {
        let start = Instant::now();
        let mut context = match self.state.lock() {
            Ok(context) => context,
            Err(poisoned) => poisoned.into_inner(),
        };
        let result = context.execute_inner(op, shader, groups, params, slots);
        if result.is_ok() {
            context.metrics.total_ns = context.metrics.total_ns.saturating_add(elapsed_ns(start));
        }
        result
    }
}

/// Estado de um slot durante o upload e o download.
struct SlotState {
    len: usize,
    produced: bool,
    write_only: bool,
}

fn exec_error(op: &'static str, detail: String) -> BackendError {
    BackendError::ExecutionFailed { op, detail }
}

impl Context {
    /// Executa e garante a liberação de todos os buffers temporários em
    /// qualquer caminho de saída.
    fn execute_inner(
        &mut self,
        op: &'static str,
        shader: ShaderKind,
        groups: [u32; 3],
        params: [u32; 16],
        slots: [Slot<'_>; 4],
    ) -> Result<[Vec<u8>; 4], BackendError> {
        for (axis, &count) in groups.iter().enumerate() {
            let limit = self.max_workgroups_per_dimension;
            if count > limit {
                return Err(exec_error(
                    op,
                    format!(
                        "grid {groups:?} excede o limite de grupos de trabalho do dispositivo ({limit} no eixo {axis})"
                    ),
                ));
            }
        }
        let mut temps: [Option<TempBuffer>; 5] = std::array::from_fn(|_| None);
        let mut readbacks: [Option<TempBuffer>; 4] = std::array::from_fn(|_| None);
        let result = self.execute_steps(
            op,
            shader,
            groups,
            params,
            slots,
            &mut temps,
            &mut readbacks,
        );
        for temp in temps
            .into_iter()
            .flatten()
            .chain(readbacks.into_iter().flatten())
        {
            self.release_temp(temp);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_steps(
        &mut self,
        op: &'static str,
        shader: ShaderKind,
        groups: [u32; 3],
        params: [u32; 16],
        slots: [Slot<'_>; 4],
        temps: &mut [Option<TempBuffer>; 5],
        readbacks: &mut [Option<TempBuffer>; 4],
    ) -> Result<[Vec<u8>; 4], BackendError> {
        let storage_usage = BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC;
        self.weight_cache.start_operation();
        let upload_start = Instant::now();
        temps[0] = Some(self.create_temp(op, 64, storage_usage)?);
        let param_bytes = crate::host::params_to_bytes(params);
        if let Some(params_temp) = temps[0].as_ref() {
            self.upload(op, params_temp, &param_bytes)?;
        }

        let mut states: [SlotState; 4] = std::array::from_fn(|_| SlotState {
            len: 0,
            produced: false,
            write_only: false,
        });
        let mut buffers: [Option<wgpu::Buffer>; 4] = std::array::from_fn(|_| None);
        let mut sizes = [4u64; 4];
        for (index, slot) in slots.iter().enumerate() {
            if let Slot::Weight(tensor) = slot {
                let (buffer, size) = self.resolve_weight(op, tensor)?;
                buffers[index] = Some(buffer);
                sizes[index] = size;
                continue;
            }
            let (bytes, len, produced, write_only): (&[u8], usize, bool, bool) = match slot {
                Slot::Empty | Slot::Weight(_) => continue,
                Slot::Read(bytes) => (bytes, bytes.len(), false, false),
                Slot::ReadWrite(bytes) => (bytes, bytes.len(), true, false),
                Slot::Write(len) => (&[], *len, true, true),
            };
            let alloc = self.create_temp(op, len as u64, storage_usage)?;
            buffers[index] = Some(alloc.buffer.clone());
            sizes[index] = alloc.size;
            states[index] = SlotState {
                len,
                produced,
                write_only,
            };
            temps[index + 1] = Some(alloc);
            if !write_only {
                if let Some(target) = temps[index + 1].as_ref() {
                    self.metrics.upload_bytes =
                        self.metrics.upload_bytes.saturating_add(bytes.len() as u64);
                    self.upload(op, target, bytes)?;
                }
            }
        }
        self.metrics.upload_ns = self
            .metrics
            .upload_ns
            .saturating_add(elapsed_ns(upload_start));

        let dispatch_start = Instant::now();
        for (index, state) in states.iter().enumerate() {
            if state.produced && state.len > 0 {
                let readback_usage = BufferUsages::MAP_READ | BufferUsages::COPY_DST;
                let readback = self.create_temp(op, state.len as u64, readback_usage)?;
                readbacks[index] = Some(readback);
            }
        }
        let do_dispatch = groups[0] > 0 && groups[1] > 0 && groups[2] > 0;
        if !do_dispatch {
            // Sem submissão, saídas novas ficam zeradas; entradas/saídas no
            // lugar mantêm o conteúdo enviado no upload.
            for (index, state) in states.iter().enumerate() {
                if state.write_only {
                    if let Some(temp) = temps[index + 1].as_ref() {
                        self.write_zeros(op, temp)?;
                    }
                }
            }
        }

        let bind_group = if do_dispatch {
            let params_temp = temps[0]
                .as_ref()
                .ok_or_else(|| exec_error(op, "buffer de parâmetros ausente".to_owned()))?;
            let mut entries = Vec::with_capacity(5);
            entries.push(BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: &params_temp.buffer,
                    offset: 0,
                    size: BufferSize::new(params_temp.size),
                }),
            });
            for index in 0..4usize {
                let (buffer, size) = match buffers[index].as_ref() {
                    Some(buffer) => (buffer, sizes[index]),
                    None => (&self.dummy_buffer, 4),
                };
                entries.push(BindGroupEntry {
                    binding: (index + 1) as u32,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer,
                        offset: 0,
                        size: BufferSize::new(size),
                    }),
                });
            }
            Some(self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("lobster-bind-group"),
                layout: &self.bind_group_layout,
                entries: &entries,
            }))
        } else {
            None
        };

        let needs_copy = states.iter().any(|state| state.produced && state.len > 0);
        if do_dispatch || needs_copy {
            let mut encoder = self
                .device
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("lobster-commands"),
                });
            if do_dispatch {
                let bind_group = bind_group
                    .as_ref()
                    .ok_or_else(|| exec_error(op, "bind group ausente".to_owned()))?;
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("lobster-compute"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipelines[shader.index()]);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
            }
            for (index, state) in states.iter().enumerate() {
                if !(state.produced && state.len > 0) {
                    continue;
                }
                let source = temps[index + 1]
                    .as_ref()
                    .ok_or_else(|| exec_error(op, "buffer de saída ausente".to_owned()))?;
                let destination = readbacks[index]
                    .as_ref()
                    .ok_or_else(|| exec_error(op, "buffer de readback ausente".to_owned()))?;
                encoder.copy_buffer_to_buffer(
                    &source.buffer,
                    0,
                    &destination.buffer,
                    0,
                    source.size,
                );
            }
            let _submission = self.queue.submit(std::iter::once(encoder.finish()));
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|err| exec_error(op, format!("poll: {err}")))?;
            if do_dispatch {
                self.metrics.dispatches = self.metrics.dispatches.saturating_add(1);
            }
        }
        self.metrics.dispatch_ns = self
            .metrics
            .dispatch_ns
            .saturating_add(elapsed_ns(dispatch_start));

        let download_start = Instant::now();
        let mut outputs: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
        for (index, state) in states.iter().enumerate() {
            if !state.produced || state.len == 0 {
                continue;
            }
            let readback = readbacks[index]
                .as_ref()
                .ok_or_else(|| exec_error(op, "buffer de readback ausente".to_owned()))?;
            outputs[index] = self.read_readback(op, readback, state.len)?;
            self.metrics.download_bytes =
                self.metrics.download_bytes.saturating_add(state.len as u64);
        }
        self.metrics.download_ns = self
            .metrics
            .download_ns
            .saturating_add(elapsed_ns(download_start));
        Ok(outputs)
    }
}
