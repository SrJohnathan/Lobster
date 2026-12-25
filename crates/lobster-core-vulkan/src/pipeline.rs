//! Criação dos pipelines de computação a partir do SPIR-V pré-gerado no build.
//!
//! Cada shader WGSL embutido foi traduzido para SPIR-V 1.0 com `naga` em
//! `build.rs` e vira um pipeline com o mesmo layout de descritores: binding 0
//! para parâmetros e bindings 1..4 para até quatro buffers de tensor.

use ash::vk;

use crate::device::Context;
use crate::error::VulkanError;
use crate::shader::{self, ShaderKind};

impl Context {
    /// Compila todos os shaders e cria os pipelines de computação.
    pub(crate) fn create_pipelines(&mut self) -> Result<(), VulkanError> {
        for kind in ShaderKind::ALL {
            let words = shader::spirv_words(kind);
            // SAFETY: `words` são palavras SPIR-V 4-alinhadas validadas em
            // tempo de build e vivem por toda a execução; o módulo é destruído
            // após a criação do pipeline, que o consome na compilação.
            unsafe {
                let module_info = vk::ShaderModuleCreateInfo::default().code(words);
                let module = self
                    .device
                    .create_shader_module(&module_info, None)
                    .map_err(|err| device_error("create_shader_module", err))?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let pipeline_info = vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(self.pipeline_layout);
                let created = self.device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&pipeline_info),
                    None,
                );
                self.device.destroy_shader_module(module, None);
                match created {
                    Ok(pipelines) => self.pipelines[kind.index()] = pipelines[0],
                    Err((partial, err)) => {
                        for pipeline in partial {
                            self.device.destroy_pipeline(pipeline, None);
                        }
                        return Err(VulkanError::Shader(format!(
                            "{}: create_compute_pipelines: {err:?}",
                            kind.label()
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

fn device_error(context: &str, result: vk::Result) -> VulkanError {
    VulkanError::Device(format!("{context}: {result:?}"))
}
