//! Escolha do backend usado pelo encoder visual.
//!
//! O encoder pode seguir o backend do runtime (`Auto`), rodar sempre no CPU
//! (`Cpu`) ou preferir a GPU (`Gpu`). Em `Gpu`, a falta de GPU ou uma falha do
//! encoder cai para o CPU com aviso, sem derrubar a requisição.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use lobster_llm_gguf::GgufFile;
use lobster_llm_tokenizer::Tokenizer;
use lobster_llm_vision::{Gemma4Vision, LlavaVision, VisionError};

use crate::error::RuntimeError;

/// Marcador textual da imagem no prompt renderizado.
pub const VISION_MARKER: &str = "<image>";

/// Backend preferido para o encoder visual.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VisionBackend {
    /// Segue o backend do runtime: CPU → CPU; GPU → GPU do runtime.
    #[default]
    Auto,
    /// Força o encoder no CPU.
    Cpu,
    /// Força o encoder na GPU (Vulkan; WGPU quando é o backend do runtime).
    Gpu,
}

impl fmt::Display for VisionBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        };
        f.write_str(name)
    }
}

impl FromStr for VisionBackend {
    type Err = String;

    /// Aceita `cpu` ou `gpu` sem diferenciar maiúsculas/minúsculas.
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            _ => Err(format!(
                "backend visual desconhecido: {raw} (use cpu ou gpu)"
            )),
        }
    }
}

/// Projetor visual carregado de um mmproj GGUF.
///
/// O tipo `clip.vision.projector_type == "gemma4v"` seleciona o encoder Gemma 4;
/// os demais mmproj usam o encoder CLIP/MLP do LLaVA 1.5.
pub enum VisionProjector {
    /// Encoder Gemma 4 com pooling espacial.
    Gemma4(Gemma4Vision),
    /// Encoder CLIP e projetor MLP do LLaVA 1.5.
    Llava(LlavaVision),
}

impl VisionProjector {
    /// Abre o arquivo mmproj e seleciona o encoder pelo tipo de projetor.
    ///
    /// # Errors
    ///
    /// Retorna erro de GGUF, de metadados ou de pesos do projetor.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        Self::from_gguf(&GgufFile::open(path)?)
    }

    /// Seleciona o encoder de um GGUF já aberto.
    ///
    /// # Errors
    ///
    /// Retorna erro de metadados ou de pesos do projetor.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, RuntimeError> {
        let gemma = file.metadata().get_str("clip.vision.projector_type") == Some("gemma4v");
        if gemma {
            Ok(Self::Gemma4(Gemma4Vision::from_gguf(file)?))
        } else {
            Ok(Self::Llava(LlavaVision::from_gguf(file)?))
        }
    }

    /// Indica se o projetor é o Gemma 4 (usa os tokens `<|image>`/`<image|>`).
    #[must_use]
    pub fn is_gemma4(&self) -> bool {
        matches!(self, Self::Gemma4(_))
    }

    /// Dimensão dos embeddings produzidos pelo projetor.
    #[must_use]
    pub fn output_width(&self) -> usize {
        match self {
            Self::Gemma4(v) => v.output_width(),
            Self::Llava(v) => v.output_width(),
        }
    }

    /// Posições ocupadas pela imagem no KV cache.
    ///
    /// # Errors
    ///
    /// Retorna erro de leitura/decodificação ou de dimensões da imagem.
    pub fn image_tokens(&self, image: &VisionImage) -> Result<usize, VisionError> {
        match (self, image) {
            (Self::Gemma4(v), VisionImage::Path(path)) => v.image_tokens(path),
            (Self::Gemma4(v), VisionImage::Bytes(bytes)) => v.image_tokens_bytes(bytes),
            (Self::Llava(v), _) => Ok(v.image_tokens()),
        }
    }
}

/// Imagem a codificar: arquivo local ou conteúdo JPEG/PNG em memória.
pub enum VisionImage {
    /// Caminho de um arquivo JPEG ou PNG.
    Path(PathBuf),
    /// Bytes de uma imagem JPEG ou PNG (por exemplo, data URL do servidor).
    Bytes(Vec<u8>),
}

/// Prompt multimodal com os tokens antes e depois da imagem.
///
/// Não guarda o projetor: o mesmo projetor carregado no servidor atende
/// requisições concorrentes.
pub struct VisionPrompt {
    gemma4: bool,
    before: Vec<u32>,
    after: Vec<u32>,
}

impl VisionPrompt {
    /// Separa o texto renderizado no marcador `<image>` e tokeniza os lados.
    ///
    /// Para o Gemma 4, o lado anterior recebe o token especial `<|image>` e o
    /// posterior começa com `<image|>`, os mesmos marcadores usados no CLI.
    ///
    /// # Errors
    ///
    /// Retorna erro se o marcador estiver ausente ou a tokenização falhar.
    pub fn prepare(
        projector: &VisionProjector,
        rendered: &str,
        tokenizer: &Tokenizer,
    ) -> Result<Self, RuntimeError> {
        let (before, after) = rendered.split_once(VISION_MARKER).ok_or_else(|| {
            VisionError::Invalid(format!("marcador {VISION_MARKER} ausente no prompt"))
        })?;
        let tokenize = |text: String, special: bool| -> Result<Vec<u32>, RuntimeError> {
            tokenizer
                .encode_with_special(&text, special)
                .map_err(|err| {
                    RuntimeError::from(VisionError::Invalid(format!("tokenizer: {err}")))
                })
        };
        let (before, after) = if projector.is_gemma4() {
            (
                tokenize(format!("{before}<|image>"), true)?,
                tokenize(format!("<image|>{after}"), false)?,
            )
        } else {
            let before = if before.is_empty() {
                Vec::new()
            } else {
                tokenize(before.to_owned(), true)?
            };
            let after = if after.is_empty() {
                Vec::new()
            } else {
                tokenize(after.to_owned(), false)?
            };
            (before, after)
        };
        Ok(Self {
            gemma4: projector.is_gemma4(),
            before,
            after,
        })
    }

    /// Indica se os tokens seguem os marcadores especiais do Gemma 4.
    #[must_use]
    pub fn is_gemma4(&self) -> bool {
        self.gemma4
    }

    /// Tokens textuais usados na amostragem e nas penalidades.
    #[must_use]
    pub fn text_tokens(&self) -> Vec<u32> {
        [self.before.as_slice(), self.after.as_slice()].concat()
    }

    /// Quantidade de tokens textuais antes e depois da imagem.
    #[must_use]
    pub fn text_len(&self) -> usize {
        self.before.len() + self.after.len()
    }

    /// Tokens de texto anteriores à imagem.
    #[must_use]
    pub fn before(&self) -> &[u32] {
        &self.before
    }

    /// Tokens de texto posteriores à imagem.
    #[must_use]
    pub fn after(&self) -> &[u32] {
        &self.after
    }
}

#[cfg(test)]
mod tests {
    use super::VisionBackend;

    #[test]
    fn parse_aceita_cpu_e_gpu() {
        assert_eq!(
            "cpu".parse::<VisionBackend>().ok(),
            Some(VisionBackend::Cpu)
        );
        assert_eq!(
            "GPU".parse::<VisionBackend>().ok(),
            Some(VisionBackend::Gpu)
        );
        assert!("vulkan".parse::<VisionBackend>().is_err());
        assert!("".parse::<VisionBackend>().is_err());
    }
}
