//! Criação do contexto WGPU: instância, seleção de adaptador, dispositivo,
//! layouts e pipelines compilados a partir dos shaders WGSL embutidos.
//!
//! A seleção prioriza GPUs discretas, depois integradas, virtuais, de CPU e
//! outros adaptadores; em empate, prefere Vulkan a DX12. Nenhuma feature
//! opcional é solicitada.

use std::borrow::Cow;
use std::sync::Mutex;

use wgpu::{
    Adapter, AdapterInfo, Backend, Backends, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, BufferBindingType, BufferDescriptor, BufferUsages,
    ComputePipeline, ComputePipelineDescriptor, Device, DeviceDescriptor, DeviceType, ErrorFilter,
    ExperimentalFeatures, Features, Instance, InstanceDescriptor, InstanceFlags, Limits,
    MemoryHints, PipelineCompilationOptions, PipelineLayoutDescriptor, PowerPreference,
    RequestAdapterOptions, ShaderModuleDescriptor, ShaderSource, ShaderStages, Trace,
};

use crate::device::Context;
use crate::error::WgpuError;
use crate::future::block_on;
use crate::metrics::WgpuDeviceInfo;
use crate::shader::{ShaderKind, source};

/// Resultado interno de `Context::create`.
pub(crate) struct Created {
    pub(crate) info: WgpuDeviceInfo,
    pub(crate) context: Context,
}

/// Serializa a criação de contexto/pipelines entre instâncias concorrentes.
static CREATE_LOCK: Mutex<()> = Mutex::new(());

/// Layouts e pipelines compilados para o conjunto de shaders do backend.
struct Pipelines {
    bind_group_layout: BindGroupLayout,
    pipelines: Vec<ComputePipeline>,
}

impl Context {
    /// Cria a instância WGPU, escolhe um adaptador e monta o contexto lógico.
    pub(crate) fn create(weight_cache_budget: u64) -> Result<Created, WgpuError> {
        let _create_guard = CREATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let backends = Backends::VULKAN | Backends::DX12;
        let instance = Instance::new(&InstanceDescriptor {
            backends,
            flags: InstanceFlags::empty(),
            ..InstanceDescriptor::default()
        });
        let candidates = find_adapters(&instance, backends)?;
        let mut last_error = None;
        for adapter in candidates {
            let adapter_info = adapter.get_info();
            let limits = adapter.limits();
            let descriptor = DeviceDescriptor {
                label: Some("lobster-core-wgpu"),
                required_features: Features::empty(),
                required_limits: limits.clone(),
                experimental_features: ExperimentalFeatures::disabled(),
                memory_hints: MemoryHints::default(),
                trace: Trace::default(),
            };
            let (device, queue) = match block_on(adapter.request_device(&descriptor)) {
                Ok(pair) => pair,
                Err(err) => {
                    last_error = Some(format!(
                        "{} ({}): {err}",
                        adapter_info.name, adapter_info.backend
                    ));
                    continue;
                }
            };
            let pipelines = create_pipelines(&device)?;
            let dummy_buffer = create_dummy_buffer(&device);
            let info = device_info(&adapter_info, &limits);
            let context = Context {
                device,
                queue,
                bind_group_layout: pipelines.bind_group_layout,
                pipelines: pipelines.pipelines,
                dummy_buffer,
                bind_group_cache: std::collections::HashMap::new(),
                weight_cache: crate::cache::WeightCache::with_budget(weight_cache_budget),
                temp_pool: Vec::new(),
                temp_pool_bytes: 0,
                device_kv_caches: std::collections::HashMap::new(),
                device_kv_cache_bytes: 0,
                device_kv_clock: 0,
                max_storage_buffer_binding_size: u64::from(limits.max_storage_buffer_binding_size),
                max_buffer_size: limits.max_buffer_size,
                max_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
                live_bytes: 0,
                metrics: crate::metrics::WgpuMetrics::default(),
            };
            return Ok(Created { info, context });
        }
        Err(WgpuError::Device(last_error.unwrap_or_else(|| {
            "nenhum adaptador WGPU pôde criar um dispositivo".into()
        })))
    }
}

/// Lista os adaptadores disponíveis ordenados pela preferência do backend.
fn find_adapters(instance: &Instance, backends: Backends) -> Result<Vec<Adapter>, WgpuError> {
    let mut adapters = instance.enumerate_adapters(backends);
    if adapters.is_empty() {
        if let Ok(adapter) = block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        })) {
            adapters.push(adapter);
        }
    }
    if adapters.is_empty() {
        if let Ok(adapter) = block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::LowPower,
            force_fallback_adapter: true,
            compatible_surface: None,
        })) {
            adapters.push(adapter);
        }
    }
    if adapters.is_empty() {
        return Err(WgpuError::Unavailable(
            "nenhum adaptador WGPU Vulkan/DX12 encontrado".to_owned(),
        ));
    }
    adapters.sort_by_key(|adapter| {
        let info = adapter.get_info();
        let device_rank = match info.device_type {
            DeviceType::DiscreteGpu => 0,
            DeviceType::IntegratedGpu => 1,
            DeviceType::VirtualGpu => 2,
            DeviceType::Cpu => 3,
            _ => 4,
        };
        let backend_rank = match info.backend {
            Backend::Vulkan => 0,
            Backend::Dx12 => 1,
            _ => 2,
        };
        (device_rank, backend_rank)
    });
    Ok(adapters)
}

/// Compila os módulos WGSL e cria os pipelines de computação compartilhados.
fn create_pipelines(device: &Device) -> Result<Pipelines, WgpuError> {
    let entries: Vec<BindGroupLayoutEntry> = (0..5)
        .map(|binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("lobster-bind-group-layout"),
        entries: &entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("lobster-pipeline-layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let mut pipelines = Vec::with_capacity(ShaderKind::COUNT);
    for kind in ShaderKind::ALL {
        let label = kind.label();
        device.push_error_scope(ErrorFilter::Validation);
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some(label),
            source: ShaderSource::Wgsl(Cow::Borrowed(source(kind))),
        });
        if let Some(err) = block_on(device.pop_error_scope()) {
            return Err(WgpuError::Shader(format!("{label} (módulo): {err}")));
        }
        device.push_error_scope(ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });
        if let Some(err) = block_on(device.pop_error_scope()) {
            return Err(WgpuError::Shader(format!("{label} (pipeline): {err}")));
        }
        pipelines.push(pipeline);
    }
    Ok(Pipelines {
        bind_group_layout,
        pipelines,
    })
}

/// Cria o buffer fictício de 4 bytes usado em bindings sem operando.
fn create_dummy_buffer(device: &Device) -> wgpu::Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("lobster-dummy"),
        size: 4,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Converte os campos do adaptador para a estrutura pública de informações.
fn device_info(info: &AdapterInfo, limits: &Limits) -> WgpuDeviceInfo {
    let device_type = match info.device_type {
        DeviceType::DiscreteGpu => "discrete",
        DeviceType::IntegratedGpu => "integrated",
        DeviceType::VirtualGpu => "virtual",
        DeviceType::Cpu => "cpu",
        _ => "other",
    };
    WgpuDeviceInfo {
        device_name: info.name.clone(),
        backend: info.backend.to_str(),
        device_type,
        vendor_id: info.vendor,
        device_id: info.device,
        driver: info.driver.clone(),
        driver_info: info.driver_info.clone(),
        max_storage_buffer_binding_size: u64::from(limits.max_storage_buffer_binding_size),
    }
}
