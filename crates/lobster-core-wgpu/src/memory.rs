//! Alocação temporária, upload e leitura de buffers WGPU.
//!
//! Buffers de armazenamento são emprestados de um pool entre operações e
//! copiados para buffers de readback antes do download. O upload usa
//! `write_buffer`, com padding local apenas quando o tamanho não é múltiplo
//! de 4 bytes; o download mapeia o buffer de readback, copia os bytes lógicos
//! e desmapeia.

use std::time::{Duration, Instant};

use lobster_core_backend::BackendError;
use wgpu::{Buffer, BufferAsyncError, BufferDescriptor, BufferUsages, MapMode, PollType};

use crate::device::Context;

/// Limite de bytes mantidos no pool de buffers temporários (64 MiB).
///
/// O pool evita criar e destruir buffers a cada operação; buffers além do
/// limite são destruídos ao serem liberados.
pub(crate) const TEMP_POOL_LIMIT_BYTES: u64 = 64 << 20;

/// Buffer temporário com o tamanho lógico arredondado para múltiplo de 4.
pub(crate) struct TempBuffer {
    pub(crate) buffer: Buffer,
    pub(crate) size: u64,
}

impl Context {
    /// Obtém um buffer temporário WGPU do pool (menor buffer compatível com o
    /// uso e tamanho pedidos) ou cria um novo, atualizando as métricas.
    pub(crate) fn create_temp(
        &mut self,
        op: &'static str,
        size: u64,
        usage: BufferUsages,
    ) -> Result<TempBuffer, BackendError> {
        let size = padded_size(size);
        let limit = self
            .max_storage_buffer_binding_size
            .min(self.max_buffer_size);
        if size > limit {
            return Err(exec_error(
                op,
                format!("buffer de {size} bytes excede o limite do dispositivo ({limit})"),
            ));
        }
        let best = self
            .temp_pool
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.usage() == usage && buffer.size() >= size)
            .min_by_key(|(_, buffer)| buffer.size())
            .map(|(index, _)| index);
        if let Some(index) = best {
            let buffer = self.temp_pool.swap_remove(index);
            self.temp_pool_bytes = self.temp_pool_bytes.saturating_sub(buffer.size());
            self.metrics.peak_live_buffer_bytes =
                self.metrics.peak_live_buffer_bytes.max(self.live_bytes);
            return Ok(TempBuffer { buffer, size });
        }
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("lobster-temp"),
            size,
            usage,
            mapped_at_creation: false,
        });
        self.metrics.buffers_allocated = self.metrics.buffers_allocated.saturating_add(1);
        self.metrics.buffer_bytes_allocated =
            self.metrics.buffer_bytes_allocated.saturating_add(size);
        self.live_bytes = self.live_bytes.saturating_add(size);
        self.metrics.peak_live_buffer_bytes =
            self.metrics.peak_live_buffer_bytes.max(self.live_bytes);
        Ok(TempBuffer { buffer, size })
    }

    /// Aloca um buffer persistente (fora do pool temporário) com o uso dado.
    pub(crate) fn allocate_persistent(
        &mut self,
        op: &'static str,
        size: u64,
        usage: BufferUsages,
    ) -> Result<TempBuffer, BackendError> {
        let size = padded_size(size);
        let limit = self
            .max_storage_buffer_binding_size
            .min(self.max_buffer_size);
        if size > limit {
            return Err(exec_error(
                op,
                format!("buffer de {size} bytes excede o limite do dispositivo ({limit})"),
            ));
        }
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("lobster-persistent"),
            size,
            usage,
            mapped_at_creation: false,
        });
        self.metrics.buffers_allocated = self.metrics.buffers_allocated.saturating_add(1);
        self.metrics.buffer_bytes_allocated =
            self.metrics.buffer_bytes_allocated.saturating_add(size);
        self.live_bytes = self.live_bytes.saturating_add(size);
        self.metrics.peak_live_buffer_bytes =
            self.metrics.peak_live_buffer_bytes.max(self.live_bytes);
        Ok(TempBuffer { buffer, size })
    }

    /// Devolve um buffer temporário ao pool ou o destrói se exceder o limite.
    pub(crate) fn release_temp(&mut self, temp: TempBuffer) {
        let capacity = temp.buffer.size();
        if self.temp_pool_bytes.saturating_add(capacity) <= TEMP_POOL_LIMIT_BYTES {
            self.temp_pool_bytes = self.temp_pool_bytes.saturating_add(capacity);
            self.temp_pool.push(temp.buffer);
            return;
        }
        self.bind_group_cache.clear();
        temp.buffer.destroy();
        self.live_bytes = self.live_bytes.saturating_sub(capacity);
    }

    /// Envia `data` para o início do buffer temporário.
    ///
    /// `write_buffer` exige tamanho e offset múltiplos de 4 bytes; quando o
    /// tamanho lógico não é múltiplo de 4, os bytes finais são completados com
    /// zero em um buffer local antes da escrita.
    pub(crate) fn upload(
        &self,
        op: &'static str,
        temp: &TempBuffer,
        data: &[u8],
    ) -> Result<(), BackendError> {
        if data.is_empty() {
            return Ok(());
        }
        let data_len = data.len() as u64;
        if data_len > temp.size {
            return Err(exec_error(
                op,
                format!(
                    "upload de {data_len} bytes excede o buffer de {} bytes",
                    temp.size
                ),
            ));
        }
        if data.len() % 4 == 0 {
            self.queue.write_buffer(&temp.buffer, 0, data);
            return Ok(());
        }
        let padded_len = padded_size(data_len);
        if padded_len > temp.size {
            return Err(exec_error(
                op,
                format!(
                    "upload alinhado de {padded_len} bytes excede o buffer de {} bytes",
                    temp.size
                ),
            ));
        }
        let Ok(padded_len) = usize::try_from(padded_len) else {
            return Err(exec_error(op, "tamanho de upload excede usize".to_owned()));
        };
        let mut padded = Vec::with_capacity(padded_len);
        padded.extend_from_slice(data);
        padded.resize(padded_len, 0);
        self.queue.write_buffer(&temp.buffer, 0, &padded);
        Ok(())
    }

    /// Resolve um peso somente leitura, reutilizando o cache persistente quando
    /// o identificador de conteúdo já foi enviado antes.
    ///
    /// Retorna o buffer, o tamanho alinhado e se a operação viu um acerto.
    /// Contabiliza acertos/misses, bytes enviados e remoções por orçamento.
    pub(crate) fn resolve_weight(
        &mut self,
        op: &'static str,
        tensor: &lobster_core_tensor::Tensor,
    ) -> Result<(Buffer, u64), BackendError> {
        let key = tensor.content_id();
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
        let size = crate::cache::weight_buffer_size(bytes.len());
        let limit = self
            .max_storage_buffer_binding_size
            .min(self.max_buffer_size);
        if size > limit {
            return Err(exec_error(
                op,
                format!("peso de {size} bytes excede o limite do dispositivo ({limit})"),
            ));
        }
        let buffer = crate::cache::create_weight_buffer(&self.device, size);
        let temp = TempBuffer {
            buffer: buffer.clone(),
            size,
        };
        if let Err(err) = self.upload(op, &temp, &bytes) {
            buffer.destroy();
            return Err(err);
        }
        self.metrics.upload_bytes = self.metrics.upload_bytes.saturating_add(bytes.len() as u64);
        let evicted = self.weight_cache.insert(key, buffer, size);
        if evicted > 0 {
            self.bind_group_cache.clear();
        }
        self.metrics.weight_cache_evictions =
            self.metrics.weight_cache_evictions.saturating_add(evicted);
        self.metrics.weight_cache_bytes = self.weight_cache.bytes();
        Ok((temp.buffer, size))
    }

    /// Preenche o buffer temporário com zeros, sem contar como upload de operando.
    pub(crate) fn write_zeros(
        &self,
        op: &'static str,
        temp: &TempBuffer,
    ) -> Result<(), BackendError> {
        let Ok(size) = usize::try_from(temp.size) else {
            return Err(exec_error(op, "tamanho de buffer excede usize".to_owned()));
        };
        let zeros = vec![0u8; size];
        self.upload(op, temp, &zeros)
    }

    /// Aguarda o dispositivo e lê `len` bytes de um buffer de readback mapeado.
    pub(crate) fn read_readback(
        &self,
        op: &'static str,
        readback: &TempBuffer,
        len: usize,
    ) -> Result<Vec<u8>, BackendError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        if len as u64 > readback.size {
            return Err(exec_error(
                op,
                format!(
                    "download de {len} bytes excede o buffer de {} bytes",
                    readback.size
                ),
            ));
        }
        let slice = readback.buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel::<Result<(), BufferAsyncError>>();
        slice.map_async(MapMode::Read, move |result| {
            // Se o poll falhar antes do callback, o receptor já pode ter sido
            // descartado; o erro do poll é reportado separadamente.
            let _ = sender.send(result);
        });
        self.poll(op)?;
        let mapped = match receiver.try_recv() {
            Ok(result) => result,
            Err(_) => {
                self.poll(op)?;
                match receiver.recv_timeout(Duration::from_secs(30)) {
                    Ok(result) => result,
                    Err(_) => {
                        return Err(exec_error(
                            op,
                            "callback de mapeamento do buffer não foi chamado".to_owned(),
                        ));
                    }
                }
            }
        };
        mapped.map_err(|err| exec_error(op, format!("map_async: {err}")))?;
        let view = slice.get_mapped_range();
        debug_assert!(view.len() >= len);
        let bytes = view[..len].to_vec();
        drop(view);
        readback.buffer.unmap();
        Ok(bytes)
    }

    /// Aguarda a submissão mais recente (e callbacks pendentes) do dispositivo.
    fn poll(&self, op: &'static str) -> Result<(), BackendError> {
        self.device
            .poll(PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|err| exec_error(op, format!("poll: {err}")))
    }
}

/// Arredonda `size` para múltiplo de 4 bytes, com mínimo de 4 bytes, para que
/// acessos `u32` no shader e o alinhamento de cópia/mapa fiquem válidos.
pub(crate) fn padded_size(size: u64) -> u64 {
    let rounded = size.div_ceil(4).saturating_mul(4);
    rounded.max(4)
}

pub(crate) fn exec_error(op: &'static str, detail: String) -> BackendError {
    BackendError::ExecutionFailed { op, detail }
}

/// Converte uma duração em nanossegundos saturando em `u64::MAX`.
pub(crate) fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}
