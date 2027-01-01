//! Tipos do contexto Vulkan e fachada pública do backend.
//!
//! A criação do dispositivo e dos pipelines fica em `context.rs` e
//! `pipeline.rs`; aqui estão o estado compartilhado, a liberação ordenada de
//! recursos em `Drop` e a API pública [`VulkanBackend`].

use std::sync::Mutex;

use ash::vk::{self, Handle};
use ash::{Device, Entry, Instance};

use crate::error::VulkanError;
use lobster_core_backend::DeviceMemoryStats;

use crate::metrics::{VulkanDeviceInfo, VulkanMetrics};

/// Estado Vulkan mantido atrás de um mutex para serializar as operações.
pub(crate) struct Context {
    /// Loader mantido vivo enquanto a instância existir.
    pub(crate) _entry: Entry,
    pub(crate) instance: Instance,
    pub(crate) device: Device,
    pub(crate) queue: vk::Queue,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) command_buffer: vk::CommandBuffer,
    pub(crate) fence: vk::Fence,
    /// Segundo command buffer usado no pipeline de upload de pesos.
    pub(crate) copy_command_buffer: vk::CommandBuffer,
    /// Fence associada a `copy_command_buffer`.
    pub(crate) copy_fence: vk::Fence,
    /// Command buffer exclusivo dos planos de execução residentes.
    pub(crate) plan_command_buffer: vk::CommandBuffer,
    /// Fence associada a `plan_command_buffer`.
    pub(crate) plan_fence: vk::Fence,
    /// Pool de consultas de timestamp usado pelo perfil do plano.
    pub(crate) plan_query_pool: vk::QueryPool,
    /// Nanossegundos por tick do contador de timestamps do dispositivo.
    pub(crate) timestamp_period: f32,
    /// Bits válidos do contador de timestamps na fila (0 = sem suporte).
    pub(crate) timestamp_valid_bits: u32,
    pub(crate) descriptor_pool: vk::DescriptorPool,
    /// Pool de descritores reutilizado a cada plano (um conjunto por despacho).
    pub(crate) plan_descriptor_pool: vk::DescriptorPool,
    pub(crate) descriptor_set_layout: vk::DescriptorSetLayout,
    /// Conjunto de descritores persistente, reutilizado entre operações.
    pub(crate) descriptor_set: vk::DescriptorSet,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipelines: [vk::Pipeline; crate::shader::ShaderKind::COUNT],
    pub(crate) dummy_buffer: vk::Buffer,
    pub(crate) dummy_memory: vk::DeviceMemory,
    pub(crate) weight_cache: crate::cache::WeightCache,
    /// Buffers de dispositivo livres para reutilização entre operações.
    pub(crate) temp_pool: Vec<crate::memory::BufferAlloc>,
    /// Soma dos bytes dos buffers em `temp_pool`.
    pub(crate) temp_pool_bytes: u64,
    /// Stagings host-visíveis livres para reutilização entre operações.
    pub(crate) staging_pool: Vec<crate::transfer::StagingAlloc>,
    /// Soma dos bytes dos stagings em `staging_pool`.
    pub(crate) staging_pool_bytes: u64,
    /// Caches K/V persistentes por identificador de sessão do modelo.
    pub(crate) device_kv_caches: std::collections::HashMap<u64, crate::plan::DeviceKvCache>,
    /// Soma dos bytes dos caches K/V persistentes.
    pub(crate) device_kv_cache_bytes: u64,
    /// Caches de estado recorrente (delta net) persistentes por sessão.
    pub(crate) device_delta_caches: std::collections::HashMap<u64, crate::plan::DeviceDeltaCache>,
    /// Soma dos bytes dos estados recorrentes persistentes.
    pub(crate) device_delta_cache_bytes: u64,
    /// Caches de estado QSA (KV q4_0 e indexador) persistentes por sessão.
    pub(crate) device_qsa_caches: std::collections::HashMap<u64, crate::plan::DeviceQsaCache>,
    /// Soma dos bytes dos estados QSA persistentes.
    pub(crate) device_qsa_cache_bytes: u64,
    /// Relógio lógico para evicção LRU dos caches K/V e do estado delta.
    pub(crate) device_kv_clock: u64,
    pub(crate) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) memory_flags: vk::MemoryPropertyFlags,
    /// Lajes de memória de dispositivo compartilhadas entre buffers.
    pub(crate) slabs: crate::slab::SlabPool,
    pub(crate) max_storage_buffer_range: u64,
    /// Soma dos heaps `DEVICE_LOCAL` do dispositivo, usada no orçamento
    /// automático do cache de pesos.
    pub(crate) device_local_bytes: u64,
    /// Identificadores de conteúdo já contabilizados no orçamento automático.
    ///
    /// O orçamento é acumulativo entre chamadas de pré-carga: carregar um
    /// segundo conjunto menor (assistant MTP, por exemplo) não pode reduzir o
    /// orçamento e expulsar os pesos do modelo alvo.
    pub(crate) budgeted_ids: std::collections::HashSet<u64>,
    /// Total em bytes (já com padding) dos pesos contabilizados no orçamento.
    pub(crate) budgeted_bytes: u64,
    /// Limites de grupos de trabalho por eixo (`maxComputeWorkGroupCount`).
    pub(crate) max_work_group_counts: [u32; 3],
    pub(crate) live_bytes: u64,
    pub(crate) metrics: VulkanMetrics,
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: o contexto só é construído depois de dispositivo e instância
        // válidos; sub-handles nulos (inicialização interrompida por erro) são
        // ignorados e os demais são destruídos na ordem inversa de criação,
        // antes do dispositivo e da instância. Buffers em pool não estão em uso
        // porque cada operação aguarda o fence antes de retornar.
        unsafe {
            self.weight_cache.destroy_all(&self.device, &mut self.slabs);
            for staging in self.staging_pool.drain(..) {
                self.device.unmap_memory(staging.memory);
                self.device.destroy_buffer(staging.buffer, None);
                self.device.free_memory(staging.memory, None);
            }
            for alloc in self.temp_pool.drain(..) {
                crate::memory::release_alloc(&self.device, &mut self.slabs, alloc);
            }
            for (_, cache) in self.device_kv_caches.drain() {
                for (_, layer) in cache.layers {
                    crate::memory::release_alloc(&self.device, &mut self.slabs, layer.keys);
                    crate::memory::release_alloc(&self.device, &mut self.slabs, layer.values);
                }
            }
            for (_, cache) in self.device_delta_caches.drain() {
                for (_, layer) in cache.layers {
                    crate::memory::release_alloc(&self.device, &mut self.slabs, layer.history);
                    crate::memory::release_alloc(&self.device, &mut self.slabs, layer.state);
                }
            }
            for (_, cache) in self.device_qsa_caches.drain() {
                for (_, layer) in cache.layers {
                    crate::memory::release_alloc(&self.device, &mut self.slabs, layer.keys);
                    crate::memory::release_alloc(&self.device, &mut self.slabs, layer.values);
                    crate::memory::release_alloc(&self.device, &mut self.slabs, layer.raw);
                    crate::memory::release_alloc(&self.device, &mut self.slabs, layer.pooled);
                }
            }
            self.slabs.destroy(&self.device);
            if self.dummy_buffer.as_raw() != 0 {
                self.device.destroy_buffer(self.dummy_buffer, None);
            }
            if self.dummy_memory.as_raw() != 0 {
                self.device.free_memory(self.dummy_memory, None);
            }
            for pipeline in self.pipelines {
                if pipeline.as_raw() != 0 {
                    self.device.destroy_pipeline(pipeline, None);
                }
            }
            if self.pipeline_layout.as_raw() != 0 {
                self.device
                    .destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.descriptor_set_layout.as_raw() != 0 {
                self.device
                    .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            }
            if self.descriptor_pool.as_raw() != 0 {
                self.device
                    .destroy_descriptor_pool(self.descriptor_pool, None);
            }
            if self.plan_descriptor_pool.as_raw() != 0 {
                self.device
                    .destroy_descriptor_pool(self.plan_descriptor_pool, None);
            }
            if self.fence.as_raw() != 0 {
                self.device.destroy_fence(self.fence, None);
            }
            if self.copy_fence.as_raw() != 0 {
                self.device.destroy_fence(self.copy_fence, None);
            }
            if self.plan_fence.as_raw() != 0 {
                self.device.destroy_fence(self.plan_fence, None);
            }
            if self.plan_query_pool.as_raw() != 0 {
                self.device.destroy_query_pool(self.plan_query_pool, None);
            }
            if self.command_pool.as_raw() != 0 {
                self.device.destroy_command_pool(self.command_pool, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Backend de computação Vulkan.
///
/// Cada operação usa o mesmo dispositivo lógico e a mesma fila de computação,
/// serializados por um `Mutex` interno para permitir `&self` concorrente. A
/// execução é síncrona: os operandos são enviados, o comando é submetido, o
/// fence é aguardado e as saídas são lidas antes do retorno.
pub struct VulkanBackend {
    info: VulkanDeviceInfo,
    pub(crate) state: Mutex<Context>,
}

impl std::fmt::Debug for VulkanBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanBackend")
            .field("device_name", &self.info.device_name)
            .field("device_type", &self.info.device_type)
            .finish_non_exhaustive()
    }
}

impl VulkanBackend {
    /// Inicializa o loader, escolhe o dispositivo com fila de computação e
    /// compila os shaders embutidos para pipelines Vulkan.
    ///
    /// Prefere GPUs discretas, depois integradas, virtuais e, por último,
    /// dispositivos de CPU. Não há dependência de extensões ou de validação.
    ///
    /// # Errors
    ///
    /// Retorna [`VulkanError::Unavailable`] se não houver loader Vulkan ou
    /// dispositivo com fila de computação e memória host-visível,
    /// [`VulkanError::Device`] para falhas de criação Vulkan e
    /// [`VulkanError::Shader`] para falhas de criação de pipelines a partir do
    /// SPIR-V gerado em tempo de build.
    pub fn new() -> Result<Self, VulkanError> {
        let env_budget = std::env::var("LOBSTER_VULKAN_CACHE_MB")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .map(|mb| mb.saturating_mul(1 << 20));
        let data = Context::create(env_budget)?;
        Ok(Self {
            info: data.info,
            state: Mutex::new(data.context),
        })
    }

    /// Inicializa o backend com um orçamento explícito de cache de pesos.
    ///
    /// O orçamento limita a soma dos buffers de pesos mantidos no dispositivo;
    /// pesos são removidos em ordem LRU quando um novo peso excede o limite.
    /// Um único peso maior que o orçamento ainda pode ser usado, mas ocupa o
    /// cache sozinho até ser substituído.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`new`](Self::new).
    pub fn new_with_weight_budget(weight_cache_budget: u64) -> Result<Self, VulkanError> {
        let data = Context::create(Some(weight_cache_budget))?;
        Ok(Self {
            info: data.info,
            state: Mutex::new(data.context),
        })
    }

    /// Informações do dispositivo Vulkan escolhido.
    #[must_use]
    pub fn device_info(&self) -> &VulkanDeviceInfo {
        &self.info
    }

    /// Retorna uma cópia dos contadores acumulados desde a criação ou do
    /// último [`reset_metrics`](Self::reset_metrics).
    #[must_use]
    pub fn metrics(&self) -> VulkanMetrics {
        match self.state.lock() {
            Ok(context) => context.metrics,
            Err(poisoned) => poisoned.into_inner().metrics,
        }
    }

    /// Zera os contadores de transferência, tempo e alocação, preservando o
    /// total atual de bytes no cache de pesos.
    pub fn reset_metrics(&self) {
        match self.state.lock() {
            Ok(mut context) => reset_counters(&mut context),
            Err(poisoned) => reset_counters(&mut poisoned.into_inner()),
        }
    }

    /// Estatísticas de memória de dispositivo (alocações reais e buffers
    /// lógicos vivos), com os picos desde o último reset.
    #[must_use]
    pub fn device_memory_stats(&self) -> DeviceMemoryStats {
        match self.state.lock() {
            Ok(context) => stats_of(&context),
            Err(poisoned) => stats_of(&poisoned.into_inner()),
        }
    }

    /// Reinicia os picos de memória para o uso atual, sem zerar contadores de
    /// transferência ou tempo.
    pub fn reset_device_memory_peak(&self) {
        let mut context = match self.state.lock() {
            Ok(context) => context,
            Err(poisoned) => poisoned.into_inner(),
        };
        context.metrics.peak_device_memory_bytes = context.metrics.device_memory_bytes;
        context.metrics.peak_live_buffer_bytes = context.live_bytes;
    }
}

// Zera os contadores acumulados preservando cache e memória já alocada.
fn reset_counters(context: &mut Context) {
    let cache_bytes = context.weight_cache.bytes();
    let device_bytes = context.metrics.device_memory_bytes;
    context.metrics = VulkanMetrics {
        weight_cache_bytes: cache_bytes,
        device_memory_bytes: device_bytes,
        peak_device_memory_bytes: device_bytes,
        ..VulkanMetrics::default()
    };
}

// Converte os contadores do contexto no contrato neutro de memória.
fn stats_of(context: &Context) -> DeviceMemoryStats {
    DeviceMemoryStats {
        allocated_bytes: context.metrics.device_memory_bytes,
        peak_allocated_bytes: context.metrics.peak_device_memory_bytes,
        live_buffer_bytes: context.live_bytes,
        peak_live_buffer_bytes: context.metrics.peak_live_buffer_bytes,
    }
}
