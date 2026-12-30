//! Preparação de um prompt multimodal com uma imagem local.

use std::path::PathBuf;

use lobster_llm_runtime::{
    Runtime, Session, VisionImage, VisionProjector, VisionPrompt as RuntimePrompt,
};
use lobster_llm_tokenizer::Tokenizer;

use crate::generate::GenerateOptions;

pub(crate) struct VisionPrompt {
    projector: VisionProjector,
    prompt: RuntimePrompt,
    image: PathBuf,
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
        let projector = VisionProjector::open(mmproj).map_err(|err| err.to_string())?;
        let prompt = RuntimePrompt::prepare(&projector, &options.prompt, tokenizer)
            .map_err(|err| err.to_string())?;
        Ok(Some(Self {
            projector,
            prompt,
            image: image.clone(),
        }))
    }

    /// Tokens textuais usados na amostragem.
    pub(crate) fn text_tokens(&self) -> Vec<u32> {
        self.prompt.text_tokens()
    }

    /// Posições ocupadas pela imagem no cache.
    pub(crate) fn image_tokens(&self) -> Result<usize, String> {
        self.projector
            .image_tokens(&VisionImage::Path(self.image.clone()))
            .map_err(|err| err.to_string())
    }

    /// Preenche texto, imagem e texto na ordem do prompt.
    pub(crate) fn prefill(&self, runtime: &Runtime, session: &mut Session) -> Result<(), String> {
        let image = VisionImage::Path(self.image.clone());
        runtime
            .prefill_vision(session, &self.projector, &self.prompt, &image)
            .map_err(|err| err.to_string())
    }
}
