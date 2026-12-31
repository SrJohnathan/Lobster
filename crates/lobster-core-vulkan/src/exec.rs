//! Despacho síncrono de um shader de computação com parâmetros e até quatro
//! buffers de dispositivo.
//!
//! O fluxo medido separa três fases: upload (alocação dos temporários e cópia
//! para buffers de staging), despacho (gravação do comando com cópias de
//! entrada, barreira, dispatch, cópias de saída, submissão e espera do fence)
//! e download (leitura das saídas do staging).

use std::time::Instant;

use ash::vk;
use lobster_core_backend::BackendError;

use crate::command::{ReadbackJob, UploadJob};
use crate::device::{Context, VulkanBackend};
use crate::memory::{BufferAlloc, elapsed_ns, exec_error};
use crate::metrics::Slot;
use crate::shader::ShaderKind;
use crate::transfer::StagingAlloc;

impl VulkanBackend {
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
            let elapsed = elapsed_ns(start);
            context.metrics.total_ns = context.metrics.total_ns.saturating_add(elapsed);
        }
        result
    }
}

/// Estado de um slot durante o upload e o download.
struct SlotState {
    len: usize,
    produced: bool,
}

impl Context {
    /// Executa e garante a liberação de todos os buffers temporários e de
    /// staging em qualquer caminho de saída.
    fn execute_inner(
        &mut self,
        op: &'static str,
        shader: ShaderKind,
        groups: [u32; 3],
        params: [u32; 16],
        slots: [Slot<'_>; 4],
    ) -> Result<[Vec<u8>; 4], BackendError> {
        for (axis, &count) in groups.iter().enumerate() {
            let limit = self.max_work_group_counts[axis];
            if count > limit {
                return Err(exec_error(
                    op,
                    format!(
                        "grid {groups:?} excede o limite de grupos de trabalho do dispositivo ({limit} no eixo {axis})"
                    ),
                ));
            }
        }
        let mut temps: [Option<BufferAlloc>; 5] = std::array::from_fn(|_| None);
        let mut stagings: Vec<StagingAlloc> = Vec::new();
        let result =
            self.execute_steps(op, shader, groups, params, slots, &mut temps, &mut stagings);
        for staging in stagings {
            self.release_staging(staging);
        }
        for alloc in temps.into_iter().flatten() {
            self.release_temp(alloc);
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
        temps: &mut [Option<BufferAlloc>; 5],
        stagings: &mut Vec<StagingAlloc>,
    ) -> Result<[Vec<u8>; 4], BackendError> {
        let do_dispatch = groups[0] > 0 && groups[1] > 0 && groups[2] > 0;
        self.weight_cache.start_operation();

        let upload_start = Instant::now();
        let params_alloc = self.create_temp(op, 64)?;
        let params_buffer = params_alloc.buffer;
        temps[0] = Some(params_alloc);
        let param_bytes = crate::host::params_to_bytes(params);
        let mut upload_jobs: Vec<UploadJob> = vec![UploadJob {
            staging_offset: 0,
            target: params_buffer,
            size: 64,
        }];
        let mut upload_specs: Vec<(u64, u64, &[u8])> = vec![(0, 64, &param_bytes)];
        let mut total_uploads: u64 = 64;

        let mut states: [SlotState; 4] = std::array::from_fn(|_| SlotState {
            len: 0,
            produced: false,
        });
        let mut buffers = [self.dummy_buffer; 4];
        let mut sizes = [4u64; 4];
        for (index, slot) in slots.iter().enumerate() {
            match slot {
                Slot::Weight(tensor) => {
                    let (buffer, size) = self.resolve_weight(op, tensor)?;
                    buffers[index] = buffer;
                    sizes[index] = size;
                    continue;
                }
                Slot::WeightQ8Planes(tensor) => {
                    let (buffer, size) = self.resolve_weight_q8_0_planes(op, tensor)?;
                    buffers[index] = buffer;
                    sizes[index] = size;
                    continue;
                }
                _ => {}
            }
            let (bytes, len, produced, write_only): (&[u8], usize, bool, bool) = match slot {
                Slot::Empty | Slot::Weight(_) | Slot::WeightQ8Planes(_) => continue,
                Slot::Read(bytes) => (bytes, bytes.len(), false, false),
                Slot::ReadWrite(bytes) => (bytes, bytes.len(), true, false),
                Slot::Write(len) => (&[], *len, true, true),
            };
            let alloc = self.create_temp(op, len as u64)?;
            let alloc_size = alloc.size;
            buffers[index] = alloc.buffer;
            sizes[index] = alloc_size;
            states[index] = SlotState { len, produced };
            temps[index + 1] = Some(alloc);
            if !write_only {
                self.metrics.upload_bytes =
                    self.metrics.upload_bytes.saturating_add(bytes.len() as u64);
            }
            if !write_only || !do_dispatch {
                let offset = total_uploads;
                total_uploads = total_uploads
                    .checked_add(alloc_size)
                    .ok_or_else(|| exec_error(op, "tamanho de upload excede u64".to_owned()))?;
                upload_jobs.push(UploadJob {
                    staging_offset: offset,
                    target: buffers[index],
                    size: alloc_size,
                });
                upload_specs.push((offset, alloc_size, if write_only { &[] } else { bytes }));
            }
        }

        let upload_staging_index = if upload_jobs.is_empty() {
            None
        } else {
            let staging = self.create_staging(op, total_uploads)?;
            if let Err(err) = self.write_staging_regions(op, &staging, &upload_specs) {
                self.release_staging(staging);
                return Err(err);
            }
            stagings.push(staging);
            Some(stagings.len() - 1)
        };
        self.metrics.upload_ns = self
            .metrics
            .upload_ns
            .saturating_add(elapsed_ns(upload_start));

        let dispatch_start = Instant::now();
        let mut readback_jobs: Vec<ReadbackJob> = Vec::new();
        let mut total_readback: u64 = 0;
        for (index, state) in states.iter().enumerate() {
            if !state.produced || state.len == 0 {
                continue;
            }
            let alloc = temps[index + 1]
                .as_ref()
                .ok_or_else(|| exec_error(op, "buffer de saída ausente".to_owned()))?;
            let offset = total_readback;
            total_readback = total_readback
                .checked_add(alloc.size)
                .ok_or_else(|| exec_error(op, "tamanho de download excede u64".to_owned()))?;
            readback_jobs.push(ReadbackJob {
                staging_offset: offset,
                source: alloc.buffer,
                size: alloc.size,
                slot: index,
                logical_len: state.len,
            });
        }
        let readback_staging_index = if readback_jobs.is_empty() {
            None
        } else {
            let staging = self.create_staging(op, total_readback)?;
            stagings.push(staging);
            Some(stagings.len() - 1)
        };

        let descriptor_set = if do_dispatch {
            self.update_descriptors(params_buffer, buffers, sizes)
        } else {
            vk::DescriptorSet::null()
        };

        let needs_submit =
            do_dispatch || upload_staging_index.is_some() || readback_staging_index.is_some();
        if needs_submit {
            self.record_and_submit(
                op,
                shader,
                groups,
                do_dispatch,
                descriptor_set,
                &upload_jobs,
                upload_staging_index.map(|idx| stagings[idx].buffer),
                &readback_jobs,
                readback_staging_index.map(|idx| stagings[idx].buffer),
            )?;
            self.metrics.syncs = self.metrics.syncs.saturating_add(1);
        }
        if do_dispatch {
            self.metrics.dispatches = self.metrics.dispatches.saturating_add(1);
        }
        self.metrics.dispatch_ns = self
            .metrics
            .dispatch_ns
            .saturating_add(elapsed_ns(dispatch_start));

        let download_start = Instant::now();
        let mut outputs: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
        if let Some(staging_index) = readback_staging_index {
            let regions: Vec<(u64, usize)> = readback_jobs
                .iter()
                .map(|job| (job.staging_offset, job.logical_len))
                .collect();
            let data = self.read_staging_regions(op, &stagings[staging_index], &regions)?;
            for (job, bytes) in readback_jobs.iter().zip(data) {
                outputs[job.slot] = bytes;
            }
        }
        for state in &states {
            if state.produced {
                self.metrics.download_bytes =
                    self.metrics.download_bytes.saturating_add(state.len as u64);
            }
        }
        self.metrics.download_ns = self
            .metrics
            .download_ns
            .saturating_add(elapsed_ns(download_start));
        Ok(outputs)
    }
}
