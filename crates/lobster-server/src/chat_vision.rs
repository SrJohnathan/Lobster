//! Preparação multimodal e despacho de geração do chat.

use lobster_llm_runtime::{
    GenerationConfig, RuntimeError, SampledToken, Session, VisionImage, VisionPrompt,
};

use crate::params::{self, ApiError};
use crate::server::ServerState;

/// Prepara a sessão: multimodal (texto→imagem→texto) ou só texto.
///
/// Retorna os tokens textuais usados como contexto de amostragem, a contagem
/// total do prompt (texto + imagem) e se a sessão já foi pré-preenchida.
///
/// # Errors
///
/// Retorna erro 400 para imagem sem `--mmproj`, data URL inválida ou contexto
/// insuficiente, e 500 para falha de encoder/tokenizer.
pub(crate) fn prepare_prompt(
    state: &ServerState,
    rendered: &str,
    image: Option<Vec<u8>>,
    max_tokens: usize,
    session: &mut Session,
) -> Result<(Vec<u32>, usize, bool), ApiError> {
    if let Some(bytes) = image {
        let projector = state.vision.as_ref().ok_or_else(|| {
            ApiError::BadRequest("servidor iniciado sem --mmproj não aceita imagens".to_owned())
        })?;
        let prompt = VisionPrompt::prepare(projector, rendered, &state.tokenizer)
            .map_err(|err| ApiError::BadRequest(err.to_string()))?;
        let visual = VisionImage::Bytes(bytes);
        let image_tokens = projector
            .image_tokens(&visual)
            .map_err(|err| ApiError::BadRequest(err.to_string()))?;
        let text_tokens = prompt.text_tokens();
        let prompt_tokens = text_tokens
            .len()
            .checked_add(image_tokens)
            .ok_or_else(|| ApiError::BadRequest("prompt excede o limite".to_owned()))?;
        params::check_context(prompt_tokens, max_tokens, state.context)?;
        state
            .runtime
            .prefill_vision(session, projector, &prompt, &visual)
            .map_err(|err| ApiError::Internal(err.to_string()))?;
        Ok((text_tokens, prompt_tokens, true))
    } else {
        let prompt_ids = state
            .tokenizer
            .encode_with_special(rendered, true)
            .map_err(|err| ApiError::Internal(err.to_string()))?;
        if prompt_ids.is_empty() {
            return Err(ApiError::BadRequest(
                "o prompt não produziu tokens".to_owned(),
            ));
        }
        params::check_context(prompt_ids.len(), max_tokens, state.context)?;
        let prompt_len = prompt_ids.len();
        Ok((prompt_ids, prompt_len, false))
    }
}

/// Gera a partir de `prompt_ids` novo ou já pré-preenchido (multimodal).
pub(crate) fn run_generate<F>(
    state: &ServerState,
    session: &mut Session,
    prompt_ids: &[u32],
    prefilled: bool,
    config: &GenerationConfig,
    on_token: F,
) -> Result<(), RuntimeError>
where
    F: FnMut(u32) -> bool,
{
    if prefilled {
        state
            .runtime
            .generate_prefilled(session, prompt_ids, config, on_token)
    } else {
        state
            .runtime
            .generate(session, prompt_ids, config, on_token)
    }
    .map(|_| ())
}

/// Gera com logprobs por token, aceitando sessão já pré-preenchida.
pub(crate) fn run_generate_with_logprobs<F>(
    state: &ServerState,
    session: &mut Session,
    prompt_ids: &[u32],
    prefilled: bool,
    config: &GenerationConfig,
    top_logprobs: usize,
    on_token: F,
) -> Result<(), RuntimeError>
where
    F: FnMut(&SampledToken) -> bool,
{
    if prefilled {
        state.runtime.generate_prefilled_with_logprobs(
            session,
            prompt_ids,
            config,
            top_logprobs,
            on_token,
        )
    } else {
        state
            .runtime
            .generate_with_logprobs(session, prompt_ids, config, top_logprobs, on_token)
    }
    .map(|_| ())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use lobster_llm_gguf::GgufFile;
    use lobster_llm_tokenizer::Tokenizer;

    #[test]
    fn prompt_do_chat_reconhece_marcadores_de_controle() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../lobster-llm-tokenizer/tests/fixtures/qwen2/ggml-vocab-qwen2.gguf");
        let gguf = GgufFile::open(path).expect("abrir fixture");
        let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
        let rendered = "<|im_start|>user\nOi<|im_end|>\n<|im_start|>assistant\n";
        let ids = tokenizer
            .encode_with_special(rendered, true)
            .expect("encode");
        let im_start = tokenizer
            .encode_with_special("<|im_start|>", false)
            .expect("encode")[0];
        let im_end = tokenizer
            .encode_with_special("<|im_end|>", false)
            .expect("encode")[0];
        assert_eq!(ids.iter().filter(|&&id| id == im_start).count(), 2);
        assert_eq!(ids.iter().filter(|&&id| id == im_end).count(), 1);
    }
}
