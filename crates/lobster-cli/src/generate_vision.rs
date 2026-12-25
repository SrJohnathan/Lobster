//! Preparação de um prompt multimodal com uma imagem local.

use std::path::PathBuf;

use lobster_llm_gguf::GgufFile;
use lobster_llm_runtime::{Gemma4Vision, LlavaVision, Runtime, Session};
use lobster_llm_tokenizer::Tokenizer;

use crate::generate::GenerateOptions;

pub(crate) struct VisionPrompt {
    vision: Vision,
    image: PathBuf,
    before: Vec<u32>,
    after: Vec<u32>,
}

enum Vision {
    Llava(LlavaVision),
    Gemma4(Gemma4Vision),
}

impl VisionPrompt {
    /// Carrega o projetor e separa os tokens ao redor da imagem.
    pub(crate) fn prepare(
        options: &GenerateOptions,
        tokenizer: &Tokenizer,
    ) -> Result<Option<Self>, String> {
        let (Some(mmproj), Some(image)) = (&options.mmproj, &options.image) else {
            return Ok(None);
        };
        let (before, after) = options
            .prompt
            .split_once("<image>")
            .ok_or("marcador <image> ausente")?;
        let file = GgufFile::open(mmproj).map_err(|err| err.to_string())?;
        let gemma = file.metadata().get_str("clip.vision.projector_type") == Some("gemma4v");
        let (before, after) = if gemma {
            let before = tokenizer
                .encode_with_special(&format!("{before}<|image>"), true)
                .map_err(|err| err.to_string())?;
            let after = tokenizer
                .encode_with_special(&format!("<image|>{after}"), false)
                .map_err(|err| err.to_string())?;
            (before, after)
        } else {
            let before = if before.is_empty() {
                Vec::new()
            } else {
                tokenizer
                    .encode(before, true)
                    .map_err(|err| err.to_string())?
            };
            let after = if after.is_empty() {
                Vec::new()
            } else {
                tokenizer
                    .encode(after, false)
                    .map_err(|err| err.to_string())?
            };
            (before, after)
        };
        let vision = if gemma {
            Vision::Gemma4(Gemma4Vision::from_gguf(&file).map_err(|err| err.to_string())?)
        } else {
            Vision::Llava(LlavaVision::from_gguf(&file).map_err(|err| err.to_string())?)
        };
        Ok(Some(Self {
            vision,
            image: image.clone(),
            before,
            after,
        }))
    }

    /// Tokens textuais usados na amostragem.
    pub(crate) fn text_tokens(&self) -> Vec<u32> {
        [self.before.as_slice(), self.after.as_slice()].concat()
    }

    /// Posições ocupadas pela imagem no cache.
    pub(crate) fn image_tokens(&self) -> Result<usize, String> {
        match &self.vision {
            Vision::Llava(v) => Ok(v.image_tokens()),
            Vision::Gemma4(v) => v.image_tokens(&self.image).map_err(|err| err.to_string()),
        }
    }

    /// Preenche texto, imagem e texto na ordem do prompt.
    pub(crate) fn prefill(&self, runtime: &Runtime, session: &mut Session) -> Result<(), String> {
        if !self.before.is_empty() {
            runtime
                .forward(session, &self.before)
                .map_err(|err| err.to_string())?;
        }
        match &self.vision {
            Vision::Llava(v) => runtime.forward_image(session, v, &self.image),
            Vision::Gemma4(v) => runtime.forward_gemma4_image(session, v, &self.image),
        }
        .map_err(|err| err.to_string())?;
        if !self.after.is_empty() {
            runtime
                .forward(session, &self.after)
                .map_err(|err| err.to_string())?;
        }
        Ok(())
    }
}
