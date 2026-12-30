//! Preparação de um prompt multimodal com uma imagem local.

use std::path::PathBuf;

use lobster_llm_runtime::{
    ChatMessage, ChatTemplate, Runtime, Session, VisionImage, VisionProjector,
    VisionPrompt as RuntimePrompt,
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
    ///
    /// `prompt` é o texto já pronto (com o template do modelo quando for o
    /// caso) contendo o marcador `<image>`.
    pub(crate) fn prepare(
        options: &GenerateOptions,
        prompt: &str,
        tokenizer: &Tokenizer,
    ) -> Result<Option<Self>, String> {
        let (Some(mmproj), Some(image)) = (&options.mmproj, &options.image) else {
            return Ok(None);
        };
        let projector = VisionProjector::open(mmproj).map_err(|err| err.to_string())?;
        let prompt =
            RuntimePrompt::prepare(&projector, prompt, tokenizer).map_err(|err| err.to_string())?;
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

/// Envolve um prompt multimodal do Gemma 4 no template de conversa quando o
/// texto ainda não traz as tags do template.
///
/// Prompts de outros modelos ou com `<|turn>`/`<turn|>` já presentes ficam
/// inalterados, preservando o modo bruto e o LLaVA.
///
/// # Errors
///
/// Retorna erro se o template do Gemma 4 não conseguir renderizar a mensagem.
pub(crate) fn wrap_prompt(template: Option<&ChatTemplate>, prompt: &str) -> Result<String, String> {
    let Some(template) = template else {
        return Ok(prompt.to_owned());
    };
    let ChatTemplate::Gemma4 = template else {
        return Ok(prompt.to_owned());
    };
    if prompt.contains("<|turn>") || prompt.contains("<turn|>") {
        return Ok(prompt.to_owned());
    }
    template
        .render(&[ChatMessage::user(prompt)], true)
        .map_err(|err| format!("template de conversa: {err}"))
}

#[cfg(test)]
mod tests {
    use super::wrap_prompt;
    use lobster_llm_runtime::ChatTemplate;

    #[test]
    fn envolve_prompt_gemma4_sem_tags() {
        let wrapped = wrap_prompt(
            Some(&ChatTemplate::Gemma4),
            "<image>Responda em português. O que aparece na imagem?",
        )
        .expect("template");
        assert_eq!(
            wrapped,
            "<|turn>user\n<image>Responda em português. O que aparece na imagem?<turn|>\n<|turn>model\n"
        );
    }

    #[test]
    fn mantem_prompt_ja_formatado_ou_outro_modelo() {
        let raw = "<|turn>user\n<image>Oi<turn|>\n<|turn>model\n";
        assert_eq!(
            wrap_prompt(Some(&ChatTemplate::Gemma4), raw).expect("ok"),
            raw
        );
        let plain = "<image>Oi";
        assert_eq!(wrap_prompt(None, plain).expect("ok"), plain);
        assert_eq!(
            wrap_prompt(Some(&ChatTemplate::ChatMl), plain).expect("ok"),
            plain
        );
    }
}
