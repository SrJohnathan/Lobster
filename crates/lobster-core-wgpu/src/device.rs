//! Tipos do contexto WGPU e fachada pública do backend.
//!
//! A criação do dispositivo e dos pipelines fica em `context.rs`; aqui estão o
//! estado compartilhado, os recursos persistentes e a API pública
//! [`WgpuBackend`].

use std::sync::Mutex;

use wgpu::{BindGroup, BindGroupLayout, ComputePipeline, Device, Queue};

use crate::error::WgpuError;
use crate::metrics::{WgpuDeviceInfo, WgpuMetrics};

/// Identidade de um bind group do plano para reutilização entre forwards.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct BindGroupKey {
    pub(crate) params_buffer: wgpu::Buffer,
    pub(crate) params_offset: u64,
    pub(crate) buffers: [wgpu::Buffer; 4],
    pub(crate) sizes: [u64; 4],
}

/// Estado WGPU mantido atrás de um mutex para serializar as operações.
pub(crate) struct Context {
    pub(crate) device: Device,
    pub(crate) queue: Queue,
    pub(crate) bind_group_layout: BindGroupLayout,
    pub(crate) pipelines: Vec<ComputePipeline>,
    pub(crate) dummy_buffer: wgpu::Buffer,
    /// Bind groups do plano já criados para o mesmo conjunto de buffers.
    pub(crate) bind_group_cache: std::collections::HashMap<BindGroupKey, BindGroup>,
    pub(crate) weight_cache: crate::cache::WeightCache,
    /// Buffers livres para reutilização entre operações.
    pub(crate) temp_pool: Vec<wgpu::Buffer>,
    /// Soma dos bytes dos buffers em `temp_pool`.
    pub(crate) temp_pool_bytes: u64,
    /// Caches K/V persistentes por identificador de sessão do modelo.
    pub(crate) device_kv_caches: std::collections::HashMap<u64, crate::plan::DeviceKvCache>,
    /// Soma dos bytes dos caches K/V persistentes.
    pub(crate) device_kv_cache_bytes: u64,
    /// Relógio lógico para evicção LRU dos caches K/V.
    pub(crate) device_kv_clock: u64,
    pub(crate) max_storage_buffer_binding_size: u64,
    pub(crate) max_buffer_size: u64,
    /// Limite de grupos de trabalho por eixo (`maxComputeWorkgroupsPerDimension`).
    pub(crate) max_workgroups_per_dimension: u32,
    pub(crate) live_bytes: u64,
    pub(crate) metrics: WgpuMetrics,
}

impl Drop for Context {
    fn drop(&mut self) {
        // Buffers em pool não estão em uso: cada operação aguarda o dispositivo
        // antes de retornar. O cache de pesos libera os próprios buffers.
        self.bind_group_cache.clear();
        for buffer in self.temp_pool.drain(..) {
            buffer.destroy();
        }
        for (_, cache) in self.device_kv_caches.drain() {
            for (_, layer) in cache.layers {
                layer.keys.destroy();
                layer.values.destroy();
            }
        }
    }
}

/// Backend de computação WGPU.
///
/// Cada operação usa o mesmo dispositivo lógico e a mesma fila, serializados
/// por um `Mutex` interno para permitir `&self` concorrente. A execução é
/// síncrona: os operandos são enviados, o comando é submetido, o dispositivo é
/// aguardado e as saídas são lidas antes do retorno.
pub struct WgpuBackend {
    info: WgpuDeviceInfo,
    pub(crate) state: Mutex<Context>,
}

impl std::fmt::Debug for WgpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuBackend")
            .field("device_name", &self.info.device_name)
            .field("backend", &self.info.backend)
            .field("device_type", &self.info.device_type)
            .finish_non_exhaustive()
    }
}

impl WgpuBackend {
    /// Inicializa a instância WGPU, escolhe um adaptador e compila os shaders
    /// WGSL embutidos em pipelines de computação.
    ///
    /// Prefere GPUs discretas, depois integradas, virtuais e, por último,
    /// dispositivos de CPU. Não solicita features opcionais.
    ///
    /// # Errors
    ///
    /// Retorna [`WgpuError::Unavailable`] se nenhum adaptador WGPU for
    /// encontrado, [`WgpuError::Device`] se nenhum adaptador conseguir criar o
    /// dispositivo e [`WgpuError::Shader`] para falhas de compilação de shader
    /// ou criação de pipeline.
    pub fn new() -> Result<Self, WgpuError> {
        Self::new_with_weight_budget(crate::cache::WEIGHT_CACHE_BUDGET_BYTES)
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
    pub fn new_with_weight_budget(weight_cache_budget: u64) -> Result<Self, WgpuError> {
        let data = Context::create(weight_cache_budget)?;
        Ok(Self {
            info: data.info,
            state: Mutex::new(data.context),
        })
    }

    /// Informações do adaptador WGPU escolhido.
    #[must_use]
    pub fn device_info(&self) -> &WgpuDeviceInfo {
        &self.info
    }

    /// Retorna uma cópia dos contadores acumulados desde a criação ou do
    /// último [`reset_metrics`](Self::reset_metrics).
    #[must_use]
    pub fn metrics(&self) -> WgpuMetrics {
        match self.state.lock() {
            Ok(context) => context.metrics,
            Err(poisoned) => poisoned.into_inner().metrics,
        }
    }

    /// Zera os contadores de transferência, tempo e alocação, preservando o
    /// total atual de bytes no cache de pesos.
    pub fn reset_metrics(&self) {
        match self.state.lock() {
            Ok(mut context) => {
                let cache_bytes = context.weight_cache.bytes();
                context.metrics = WgpuMetrics {
                    weight_cache_bytes: cache_bytes,
                    ..WgpuMetrics::default()
                };
            }
            Err(poisoned) => {
                let mut context = poisoned.into_inner();
                let cache_bytes = context.weight_cache.bytes();
                context.metrics = WgpuMetrics {
                    weight_cache_bytes: cache_bytes,
                    ..WgpuMetrics::default()
                };
            }
        }
    }
}
