//! Criação do contexto Vulkan: instância, seleção de dispositivo, dispositivo
//! lógico, fila, pool de comandos, descritores e buffers persistentes.
//!
//! O backend usa Vulkan 1.0 sem extensões. A seleção prioriza GPUs discretas,
//! depois integradas, virtuais e, por fim, dispositivos de CPU; todos precisam
//! de uma fila com computação e de memória host-visível.

use ash::{Entry, vk};

use crate::device::Context;
use crate::error::VulkanError;
use crate::metrics::{VulkanDeviceInfo, VulkanMetrics};
use crate::shader::ShaderKind;

/// Resultado interno de `Context::create`.
pub(crate) struct Created {
    pub(crate) info: VulkanDeviceInfo,
    pub(crate) context: Context,
}

/// Dados do adaptador físico escolhido antes da criação do dispositivo lógico.
struct Selection {
    physical: vk::PhysicalDevice,
    queue_family: u32,
    timestamp_valid_bits: u32,
    info: VulkanDeviceInfo,
}

impl Context {
    /// Carrega o loader, seleciona o dispositivo e cria o contexto lógico.
    pub(crate) fn create(weight_cache_budget: Option<u64>) -> Result<Created, VulkanError> {
        // SAFETY: `Entry::load` carrega apenas a biblioteca do sistema; todos
        // os handles retornados são validados antes de qualquer uso.
        let entry = unsafe { Entry::load() }.map_err(|err| {
            VulkanError::Unavailable(format!("loader Vulkan não encontrado: {err}"))
        })?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"lobster")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"lobster-core-vulkan")
            .engine_version(vk::make_api_version(0, 1, 0, 0))
            .api_version(vk::API_VERSION_1_0);
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        // SAFETY: `instance_info` é válido e não retém ponteiros após a chamada.
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|err| VulkanError::Device(format!("create_instance: {err:?}")))?;

        let selection = match select_device(&instance) {
            Ok(selection) => selection,
            Err(err) => {
                // SAFETY: instância recém-criada e única referência.
                unsafe { instance.destroy_instance(None) };
                return Err(err);
            }
        };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(selection.physical) };
        let cached_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let coherent_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let visible_flags = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let memory_flags = if crate::memory::find_memory_type(
            &memory_properties,
            u32::MAX,
            cached_flags,
        )
        .is_some()
        {
            cached_flags
        } else if crate::memory::find_memory_type(&memory_properties, u32::MAX, coherent_flags)
            .is_some()
        {
            coherent_flags
        } else if crate::memory::find_memory_type(&memory_properties, u32::MAX, visible_flags)
            .is_some()
        {
            visible_flags
        } else {
            // SAFETY: instância válida.
            unsafe { instance.destroy_instance(None) };
            return Err(VulkanError::Unavailable(
                "dispositivo sem memória host-visível".to_owned(),
            ));
        };

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(selection.queue_family)
            .queue_priorities(&priorities);
        let queue_infos = [queue_info];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos);
        // SAFETY: os ponteiros em `device_info` valem durante a chamada.
        let device = match unsafe { instance.create_device(selection.physical, &device_info, None) }
        {
            Ok(device) => device,
            Err(err) => {
                // SAFETY: instância válida.
                unsafe { instance.destroy_instance(None) };
                return Err(VulkanError::Device(format!("create_device: {err:?}")));
            }
        };
        // SAFETY: a família foi validada com queue_count > 0 na seleção.
        let queue = unsafe { device.get_device_queue(selection.queue_family, 0) };
        let limits = unsafe { instance.get_physical_device_properties(selection.physical) }.limits;

        let mut context = Self {
            _entry: entry,
            instance,
            device,
            queue,
            command_pool: vk::CommandPool::null(),
            command_buffer: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            copy_command_buffer: vk::CommandBuffer::null(),
            copy_fence: vk::Fence::null(),
            plan_command_buffer: vk::CommandBuffer::null(),
            plan_fence: vk::Fence::null(),
            plan_query_pool: vk::QueryPool::null(),
            timestamp_period: limits.timestamp_period,
            timestamp_valid_bits: selection.timestamp_valid_bits,
            descriptor_pool: vk::DescriptorPool::null(),
            plan_descriptor_pool: vk::DescriptorPool::null(),
            descriptor_set_layout: vk::DescriptorSetLayout::null(),
            descriptor_set: vk::DescriptorSet::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipelines: [vk::Pipeline::null(); ShaderKind::COUNT],
            dummy_buffer: vk::Buffer::null(),
            dummy_memory: vk::DeviceMemory::null(),
            weight_cache: match weight_cache_budget {
                Some(budget) => crate::cache::WeightCache::with_budget(budget),
                None => crate::cache::WeightCache::with_auto_budget(
                    crate::cache::WEIGHT_CACHE_BUDGET_BYTES,
                ),
            },
            temp_pool: Vec::new(),
            temp_pool_bytes: 0,
            staging_pool: Vec::new(),
            staging_pool_bytes: 0,
            device_kv_caches: std::collections::HashMap::new(),
            device_kv_cache_bytes: 0,
            device_delta_caches: std::collections::HashMap::new(),
            device_delta_cache_bytes: 0,
            device_qsa_caches: std::collections::HashMap::new(),
            device_qsa_cache_bytes: 0,
            device_kv_clock: 0,
            memory_properties,
            memory_flags,
            slabs: crate::slab::SlabPool::new(slab_alignment(&limits)),
            max_storage_buffer_range: selection.info.max_storage_buffer_range,
            device_local_bytes: device_local_heap_bytes(&memory_properties),
            budgeted_ids: std::collections::HashSet::new(),
            budgeted_bytes: 0,
            max_work_group_counts: limits.max_compute_work_group_count,
            live_bytes: 0,
            metrics: VulkanMetrics::default(),
        };
        // Se `initialize` falhar, `context` é descartado e `Drop` libera os
        // handles já criados sem tocar em handles nulos.
        context.initialize(selection.queue_family)?;
        Ok(Created {
            info: selection.info,
            context,
        })
    }
}

/// Seleciona o dispositivo físico com fila de computação de maior prioridade.
fn select_device(instance: &ash::Instance) -> Result<Selection, VulkanError> {
    // SAFETY: `instance` é um handle válido criado pelo chamador.
    let physicals = unsafe { instance.enumerate_physical_devices() }
        .map_err(|err| VulkanError::Device(format!("enumerate_physical_devices: {err:?}")))?;
    let mut best: Option<(i32, vk::PhysicalDevice, u32)> = None;
    for physical in physicals {
        // SAFETY: `physical` pertence a `instance`.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let Some(family_index) = families.iter().position(|props| {
            props.queue_flags.contains(vk::QueueFlags::COMPUTE) && props.queue_count > 0
        }) else {
            continue;
        };
        // SAFETY: `physical` pertence a `instance`.
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 2,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 0,
            _ => -1,
        };
        if best.as_ref().is_none_or(|&(current, _, _)| score > current) {
            best = Some((score, physical, family_index as u32));
        }
    }
    let Some((_, physical, queue_family)) = best else {
        return Err(VulkanError::Unavailable(
            "nenhum dispositivo Vulkan com fila de computação".to_owned(),
        ));
    };
    // SAFETY: `physical` pertence a `instance`.
    let properties = unsafe { instance.get_physical_device_properties(physical) };
    let device_name = properties
        .device_name_as_c_str()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "desconhecido".to_owned());
    Ok(Selection {
        physical,
        queue_family,
        timestamp_valid_bits: families_timestamp_bits(instance, physical, queue_family),
        info: VulkanDeviceInfo {
            device_name,
            api_version: properties.api_version,
            driver_version: properties.driver_version,
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            device_type: match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
                vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
                vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
                vk::PhysicalDeviceType::CPU => "cpu",
                _ => "other",
            },
            max_storage_buffer_range: u64::from(properties.limits.max_storage_buffer_range),
        },
    })
}

/// Soma dos tamanhos dos heaps que possuem ao menos um tipo `DEVICE_LOCAL`.
fn device_local_heap_bytes(properties: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    let mut total = 0u64;
    for heap in 0..properties.memory_heap_count as usize {
        let heap_index = heap as u32;
        let local = (0..properties.memory_type_count as usize).any(|kind| {
            properties.memory_types[kind].heap_index == heap_index
                && properties.memory_types[kind]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        if local {
            total = total.saturating_add(properties.memory_heaps[heap].size);
        }
    }
    total
}

/// Alinhamento exigido para offsets de bind de buffers nas lajes.
fn slab_alignment(limits: &vk::PhysicalDeviceLimits) -> u64 {
    limits
        .min_storage_buffer_offset_alignment
        .max(limits.buffer_image_granularity)
        .max(limits.min_memory_map_alignment as u64)
        .max(256)
}

pub(crate) fn device_error(context: &str, result: vk::Result) -> VulkanError {
    VulkanError::Device(format!("{context}: {result:?}"))
}

/// Bits válidos do contador de timestamps da família de filas escolhida.
fn families_timestamp_bits(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    queue_family: u32,
) -> u32 {
    // SAFETY: `physical` pertence à instância e a família foi validada antes.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    families
        .get(queue_family as usize)
        .map(|props| props.timestamp_valid_bits)
        .unwrap_or(0)
}
