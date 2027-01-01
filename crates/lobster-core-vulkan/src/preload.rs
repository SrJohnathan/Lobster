//! Pré-carga em lote de pesos no cache Vulkan.
//!
//! Pesos comuns vão no layout bruto; pesos Q8_0 (todos consumidos por
//! `mat_mul_q8_0` na pré-carga de pesos lineares) são reempacotados no layout
//! de planos (`q8_0_layout`) um tensor por vez, para não manter cópias
//! adicionais de todos os pesos em RAM do host. Os blocos de 16 MiB são
//! enviados por `preload_chunk`, sobrepondo a cópia host com a cópia Vulkan.

use std::borrow::Cow;
use std::collections::HashSet;

use lobster_core_backend::BackendError;
use lobster_core_tensor::{DType, Tensor};

use crate::cache::{LAYOUT_Q8_0_PLANES, LAYOUT_RAW, WeightKey};
use crate::device::Context;
use crate::host::dense_to_f32_bytes;
use crate::memory::{BufferAlloc, exec_error, padded_size, release_alloc};
use crate::preload_chunk::{PendingWeight, too_large, upload_pending};
use crate::q8_0_layout;
use crate::slab::SlabPool;

impl Context {
    /// Ajusta o orçamento automático do cache para caber todos os pesos já
    /// pré-carregados no contexto, limitado a 2/3 da memória `DEVICE_LOCAL`.
    ///
    /// O total é acumulado por `content_id` entre chamadas: pré-carregar um
    /// conjunto menor depois (como o assistant MTP) mantém o orçamento dos
    /// pesos já registrados. Emite um aviso quando os pesos não cabem no
    /// orçamento efetivo, pois nesse caso serão reenviados durante a execução.
    fn adjust_auto_budget(&mut self, weights: &[&Tensor]) {
        for &tensor in weights {
            if !self.budgeted_ids.insert(tensor.content_id()) {
                continue;
            }
            let bytes = match tensor.as_bytes() {
                Some(raw) => raw.len() as u64,
                None => (tensor.len() as u64).saturating_mul(4),
            };
            self.budgeted_bytes = self.budgeted_bytes.saturating_add(padded_size(bytes));
        }
        let total = self.budgeted_bytes;
        let desired = crate::cache::desired_auto_budget(total, self.device_local_bytes);
        self.weight_cache.set_auto_budget(desired);
        if let Some(warning) = crate::cache::budget_warning(total, self.weight_cache.budget()) {
            eprintln!("{warning}");
        }
    }

    /// Envia em lote os pesos que ainda não estão no cache persistente.
    ///
    /// Duplicatas por `content_id` são enviadas uma única vez. Pesos Q8_0 vão
    /// para o cache no layout de planos (`LAYOUT_Q8_0_PLANES`); os demais, no
    /// layout bruto (`LAYOUT_RAW`). Em caso de erro, todos os buffers alocados
    /// nesta chamada são liberados e o cache não é alterado.
    pub(crate) fn preload_weights<'a>(
        &mut self,
        weights: &'a [&'a Tensor],
    ) -> Result<(), BackendError> {
        const OP: &str = "preload_weights";
        self.weight_cache.start_operation();
        self.adjust_auto_budget(weights);
        let mut seen = HashSet::new();
        let mut pending: Vec<PendingWeight<'a>> = Vec::new();
        let mut planes: Vec<&'a Tensor> = Vec::new();
        let mut done: Vec<(WeightKey, BufferAlloc)> = Vec::new();
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut uploaded = 0u64;
        for &tensor in weights {
            let content = tensor.content_id();
            if !seen.insert(content) {
                continue;
            }
            if tensor.dtype() == DType::Q8_0 {
                if self
                    .weight_cache
                    .get((content, LAYOUT_Q8_0_PLANES))
                    .is_some()
                {
                    hits += 1;
                } else {
                    planes.push(tensor);
                }
                continue;
            }
            let key = (content, LAYOUT_RAW);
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
                self.abort_preload(pending, done);
                return Err(too_large(OP, size, self.max_storage_buffer_range));
            }
            let alloc = match self.allocate_device_raw(size) {
                Ok(alloc) => alloc,
                Err(err) => {
                    self.abort_preload(pending, done);
                    return Err(exec_error(OP, err.to_string()));
                }
            };
            misses += 1;
            uploaded = uploaded.saturating_add(bytes.len() as u64);
            pending.push(PendingWeight { key, alloc, bytes });
        }
        if let Err(err) = upload_pending(self, OP, &pending) {
            self.abort_preload(pending, done);
            return Err(err);
        }
        for weight in pending {
            done.push((weight.key, weight.alloc));
        }
        // Q8_0 no layout de planos: reempacota um tensor por vez.
        for tensor in planes {
            let weight = match self.pack_q8_0_pending(OP, tensor) {
                Ok(weight) => weight,
                Err(err) => {
                    self.abort_preload(Vec::new(), done);
                    return Err(err);
                }
            };
            let key = weight.key;
            if let Err(err) = upload_pending(self, OP, std::slice::from_ref(&weight)) {
                let freed = release_pending(&self.device, &mut self.slabs, vec![weight]);
                if freed > 0 {
                    self.record_device_free(freed);
                }
                self.abort_preload(Vec::new(), done);
                return Err(err);
            }
            misses += 1;
            uploaded = uploaded.saturating_add(weight.bytes.len() as u64);
            done.push((key, weight.alloc));
        }
        for (key, alloc) in done {
            let (evicted, freed) =
                self.weight_cache
                    .insert(&self.device, &mut self.slabs, key, alloc);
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

    /// Libera os buffers de uma pré-carga que falhou (nada foi inserido).
    fn abort_preload(
        &mut self,
        pending: Vec<PendingWeight<'_>>,
        done: Vec<(WeightKey, BufferAlloc)>,
    ) {
        let mut freed = release_pending(&self.device, &mut self.slabs, pending);
        for (_, alloc) in done {
            freed = freed.saturating_add(alloc.memory_bytes);
            release_alloc(&self.device, &mut self.slabs, alloc);
        }
        if freed > 0 {
            self.record_device_free(freed);
        }
    }

    /// Aloca e reempacota um peso Q8_0 no layout de planos, pronto para envio.
    fn pack_q8_0_pending<'a>(
        &mut self,
        op: &'static str,
        tensor: &'a Tensor,
    ) -> Result<PendingWeight<'a>, BackendError> {
        let dims = tensor.shape().dims();
        let (rows, cols) = match dims {
            [rows, cols] => (*rows, *cols),
            _ => return Err(exec_error(op, "peso Q8_0 precisa ser matriz 2D".to_owned())),
        };
        if cols % q8_0_layout::BLOCK_VALUES != 0 {
            return Err(exec_error(
                op,
                format!("colunas ({cols}) não são múltiplas de 32 no peso Q8_0"),
            ));
        }
        let chunks = cols / q8_0_layout::BLOCK_VALUES;
        let raw = tensor
            .as_bytes()
            .ok_or_else(|| exec_error(op, "peso Q8_0 sem bytes acessíveis".to_owned()))?;
        let packed = q8_0_layout::pack(raw, rows, chunks)
            .ok_or_else(|| exec_error(op, "bytes do peso Q8_0 inconsistentes".to_owned()))?;
        let size = padded_size(packed.len() as u64);
        if size > self.max_storage_buffer_range {
            return Err(too_large(op, size, self.max_storage_buffer_range));
        }
        let alloc = self
            .allocate_device_raw(size)
            .map_err(|err| exec_error(op, err.to_string()))?;
        Ok(PendingWeight {
            key: (tensor.content_id(), LAYOUT_Q8_0_PLANES),
            alloc,
            bytes: Cow::Owned(packed),
        })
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
