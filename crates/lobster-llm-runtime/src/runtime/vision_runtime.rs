//! Operações de imagem do runtime (encoder visual e inserção de embeddings).

use std::path::Path;

use lobster_core_backend::Backend;
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::Tensor;
use lobster_llm_models::{Architecture, ModelError};
use lobster_llm_vision::{Gemma4Vision, LlavaVision};

use crate::backend::BackendKind;
use crate::error::RuntimeError;
use crate::runtime::{Runtime, Session};
use crate::vision::{VisionBackend, VisionImage, VisionProjector, VisionPrompt};

impl Runtime {
    /// Codifica uma imagem local e insere seus embeddings na sessão.
    ///
    /// O chamador deve inserir os tokens de texto anteriores e posteriores
    /// à imagem conforme o template do modelo.
    ///
    /// # Errors
    ///
    /// Retorna erro de imagem, encoder, dimensão ou capacidade do cache.
    pub fn forward_image(
        &self,
        session: &mut Session,
        vision: &LlavaVision,
        path: impl AsRef<Path>,
    ) -> Result<(), RuntimeError> {
        let image = VisionImage::Path(path.as_ref().to_path_buf());
        self.forward_image_source(session, vision, &image)
    }

    /// Codifica uma imagem em memória com o projetor LLaVA e avança a sessão.
    ///
    /// # Errors
    ///
    /// Retorna erro de imagem, encoder, dimensão ou capacidade do cache.
    pub fn forward_image_bytes(
        &self,
        session: &mut Session,
        vision: &LlavaVision,
        bytes: &[u8],
    ) -> Result<(), RuntimeError> {
        let image = VisionImage::Bytes(bytes.to_vec());
        self.forward_image_source(session, vision, &image)
    }

    // Valida e insere a imagem LLaVA na sessão.
    fn forward_image_source(
        &self,
        session: &mut Session,
        vision: &LlavaVision,
        image: &VisionImage,
    ) -> Result<(), RuntimeError> {
        if vision.output_width() != self.model.config().n_embd {
            return Err(ModelError::InvalidConfig(
                "projetor visual incompatível com o modelo de linguagem",
            )
            .into());
        }
        if session
            .len()
            .checked_add(vision.image_tokens())
            .is_none_or(|n| n > session.capacity())
        {
            return Err(ModelError::ContextLengthExceeded {
                capacity: session.capacity(),
            }
            .into());
        }
        let embeddings = self.encode_llava_vision(vision, image)?;
        self.forward_embeddings(session, &embeddings)
    }

    /// Codifica uma imagem com o projetor Gemma 4 e avança a sessão.
    ///
    /// Retorna erro para dimensões incompatíveis ou falha no encoder.
    pub fn forward_gemma4_image(
        &self,
        session: &mut Session,
        vision: &Gemma4Vision,
        path: impl AsRef<Path>,
    ) -> Result<(), RuntimeError> {
        let image = VisionImage::Path(path.as_ref().to_path_buf());
        self.forward_gemma4_image_source(session, vision, &image)
    }

    /// Codifica uma imagem em memória com o projetor Gemma 4 e avança a sessão.
    ///
    /// # Errors
    ///
    /// Retorna erro de imagem, encoder, dimensão ou capacidade do cache.
    pub fn forward_gemma4_image_bytes(
        &self,
        session: &mut Session,
        vision: &Gemma4Vision,
        bytes: &[u8],
    ) -> Result<(), RuntimeError> {
        let image = VisionImage::Bytes(bytes.to_vec());
        self.forward_gemma4_image_source(session, vision, &image)
    }

    // Valida e insere a imagem Gemma 4 na sessão.
    fn forward_gemma4_image_source(
        &self,
        session: &mut Session,
        vision: &Gemma4Vision,
        image: &VisionImage,
    ) -> Result<(), RuntimeError> {
        if self.config().architecture != Architecture::Gemma4 {
            return Err(ModelError::InvalidConfig("projetor Gemma 4 exige modelo Gemma 4").into());
        }
        if vision.output_width() != self.config().n_embd {
            return Err(ModelError::InvalidConfig("projetor visual incompatível").into());
        }
        let tokens = match image {
            VisionImage::Path(path) => vision.image_tokens(path)?,
            VisionImage::Bytes(bytes) => vision.image_tokens_bytes(bytes)?,
        };
        if tokens > session.capacity() - session.len() {
            return Err(ModelError::ContextLengthExceeded {
                capacity: session.capacity(),
            }
            .into());
        }
        let embeddings = self.encode_gemma4_vision(vision, image)?;
        self.forward_embeddings(session, &embeddings)
    }

    /// Insere texto antes, a imagem e texto depois na sessão.
    ///
    /// O encoder usa o backend visual escolhido em
    /// [`set_vision_backend`](Self::set_vision_backend); falha na GPU cai para
    /// o CPU com aviso.
    ///
    /// # Errors
    ///
    /// Retorna erro de token, imagem, encoder ou capacidade do cache.
    pub fn prefill_vision(
        &self,
        session: &mut Session,
        projector: &VisionProjector,
        prompt: &VisionPrompt,
        image: &VisionImage,
    ) -> Result<(), RuntimeError> {
        if !prompt.before().is_empty() {
            self.forward(session, prompt.before())?;
        }
        match projector {
            VisionProjector::Gemma4(vision) => {
                self.forward_gemma4_image_source(session, vision, image)?
            }
            VisionProjector::Llava(vision) => self.forward_image_source(session, vision, image)?,
        }
        if !prompt.after().is_empty() {
            self.forward(session, prompt.after())?;
        }
        Ok(())
    }

    // Backend GPU/forçado para o encoder, ou `None` quando deve usar o CPU.
    fn vision_gpu_backend(&self) -> Option<&dyn Backend> {
        match self.vision_backend {
            VisionBackend::Cpu => None,
            VisionBackend::Auto => {
                (self.backend_kind != BackendKind::Cpu).then_some(self.backend.as_ref())
            }
            VisionBackend::Gpu => {
                if self.backend_kind != BackendKind::Cpu {
                    Some(self.backend.as_ref())
                } else {
                    self.vision_gpu.as_deref()
                }
            }
        }
    }

    // Codifica no CPU: reutiliza o backend CPU do runtime ou cria um temporário.
    fn encode_gemma4_cpu(
        &self,
        vision: &Gemma4Vision,
        image: &VisionImage,
    ) -> Result<Tensor, RuntimeError> {
        if self.backend_kind == BackendKind::Cpu {
            self.encode_gemma4_on(vision, image, self.backend.as_ref())
        } else {
            let backend = CpuBackend::with_threads(self.threads)?;
            self.encode_gemma4_on(vision, image, &backend)
        }
    }

    // Executa uma imagem no encoder Gemma 4 com o backend informado.
    fn encode_gemma4_on(
        &self,
        vision: &Gemma4Vision,
        image: &VisionImage,
        backend: &dyn Backend,
    ) -> Result<Tensor, RuntimeError> {
        let embeddings = match image {
            VisionImage::Path(path) => {
                vision.encode_file_with_threads(backend, path, self.threads)?
            }
            VisionImage::Bytes(bytes) => {
                vision.encode_bytes_with_threads(backend, bytes, self.threads)?
            }
        };
        Ok(embeddings)
    }

    // Codifica no CPU para o encoder LLaVA, com o mesmo critério do Gemma 4.
    fn encode_llava_cpu(
        &self,
        vision: &LlavaVision,
        image: &VisionImage,
    ) -> Result<Tensor, RuntimeError> {
        if self.backend_kind == BackendKind::Cpu {
            self.encode_llava_on(vision, image, self.backend.as_ref())
        } else {
            let backend = CpuBackend::with_threads(self.threads)?;
            self.encode_llava_on(vision, image, &backend)
        }
    }

    // Executa uma imagem no encoder LLaVA com o backend informado.
    fn encode_llava_on(
        &self,
        vision: &LlavaVision,
        image: &VisionImage,
        backend: &dyn Backend,
    ) -> Result<Tensor, RuntimeError> {
        let embeddings = match image {
            VisionImage::Path(path) => vision.encode_file(backend, path)?,
            VisionImage::Bytes(bytes) => vision.encode_bytes(backend, bytes)?,
        };
        Ok(embeddings)
    }

    // Codifica com o backend visual escolhido; se a GPU falhar, cai no CPU
    // com um aviso no log e tenta de novo.
    fn encode_gemma4_vision(
        &self,
        vision: &Gemma4Vision,
        image: &VisionImage,
    ) -> Result<Tensor, RuntimeError> {
        let gpu = self.vision_gpu_backend();
        with_gpu_fallback(
            gpu,
            |backend| self.encode_gemma4_on(vision, image, backend),
            || self.encode_gemma4_cpu(vision, image),
            |err| eprintln!("aviso: encoder visual falhou na GPU ({err}); usando CPU"),
        )
    }

    // Mesmo fallback do encoder visual para o caminho LLaVA.
    fn encode_llava_vision(
        &self,
        vision: &LlavaVision,
        image: &VisionImage,
    ) -> Result<Tensor, RuntimeError> {
        let gpu = self.vision_gpu_backend();
        with_gpu_fallback(
            gpu,
            |backend| self.encode_llava_on(vision, image, backend),
            || self.encode_llava_cpu(vision, image),
            |err| eprintln!("aviso: encoder visual falhou na GPU ({err}); usando CPU"),
        )
    }
}

// Executa o encoder na GPU quando há backend GPU; em erro, avisa e repete no
// CPU. Sem GPU, o CPU roda direto e sem aviso.
fn with_gpu_fallback<T, G, C, W>(
    gpu: Option<&dyn Backend>,
    run_gpu: G,
    run_cpu: C,
    warn: W,
) -> Result<T, RuntimeError>
where
    G: FnOnce(&dyn Backend) -> Result<T, RuntimeError>,
    C: FnOnce() -> Result<T, RuntimeError>,
    W: FnOnce(&RuntimeError),
{
    match gpu {
        Some(backend) => match run_gpu(backend) {
            Ok(value) => Ok(value),
            Err(err) => {
                warn(&err);
                run_cpu()
            }
        },
        None => run_cpu(),
    }
}

#[cfg(test)]
#[path = "vision_runtime_tests.rs"]
mod tests;
