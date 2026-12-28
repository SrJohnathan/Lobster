//! Validação de requisições OpenAI e construção de parâmetros de geração.

use std::io;
use std::time::{SystemTime, UNIX_EPOCH};

use lobster_llm_runtime::{ChatMessage, SamplingParams};
use serde_json::Value;

/// Erro tratado pelo servidor HTTP.
#[derive(Debug)]
pub(crate) enum ApiError {
    /// Requisição inválida (HTTP 400).
    BadRequest(String),
    /// Falha interna (HTTP 500).
    Internal(String),
    /// Erro de escrita no socket (conexão fechada etc.).
    Io(io::Error),
}

impl From<io::Error> for ApiError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Requisição validada de `/v1/chat/completions`.
pub(crate) struct ChatRequest {
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) max_tokens: usize,
    pub(crate) stream: bool,
    pub(crate) sampling: SamplingParams,
    pub(crate) stop: Vec<String>,
    pub(crate) logprobs: bool,
    pub(crate) top_logprobs: usize,
}

/// Requisição validada de `/v1/completions`.
pub(crate) struct CompletionRequest {
    pub(crate) prompt: String,
    pub(crate) max_tokens: usize,
    pub(crate) stream: bool,
    pub(crate) sampling: SamplingParams,
    pub(crate) stop: Vec<String>,
    pub(crate) logprobs: bool,
    pub(crate) top_logprobs: usize,
}

/// Converte um objeto JSON em requisição de chat.
pub(crate) fn parse_chat_request(value: &Value) -> Result<ChatRequest, ApiError> {
    let array = value
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::BadRequest("campo 'messages' (array) é obrigatório".to_owned()))?;
    if array.is_empty() {
        return Err(ApiError::BadRequest(
            "'messages' não pode ser vazio".to_owned(),
        ));
    }
    let mut messages = Vec::with_capacity(array.len());
    for (index, item) in array.iter().enumerate() {
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::BadRequest(format!("messages[{index}].role ausente")))?;
        let content = item.get("content").and_then(Value::as_str).ok_or_else(|| {
            ApiError::BadRequest(format!("messages[{index}].content precisa ser string"))
        })?;
        let role = match role {
            "system" | "developer" => lobster_llm_runtime::Role::System,
            "user" => lobster_llm_runtime::Role::User,
            "assistant" => lobster_llm_runtime::Role::Assistant,
            other => {
                return Err(ApiError::BadRequest(format!(
                    "messages[{index}].role desconhecido: {other}"
                )));
            }
        };
        messages.push(ChatMessage::new(role, content));
    }
    let (logprobs, top_logprobs) = parse_logprobs(value, false)?;
    Ok(ChatRequest {
        messages,
        max_tokens: parse_max_tokens(value)?,
        stream: parse_stream(value),
        sampling: parse_sampling(value)?,
        stop: parse_stop(value)?,
        logprobs,
        top_logprobs,
    })
}

/// Converte um objeto JSON em requisição de completion.
pub(crate) fn parse_completion_request(value: &Value) -> Result<CompletionRequest, ApiError> {
    let prompt = value
        .get("prompt")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::BadRequest("campo 'prompt' (string) é obrigatório".to_owned()))?
        .to_owned();
    if prompt.is_empty() {
        return Err(ApiError::BadRequest(
            "'prompt' não pode ser vazio".to_owned(),
        ));
    }
    let (logprobs, top_logprobs) = parse_logprobs(value, true)?;
    Ok(CompletionRequest {
        prompt,
        max_tokens: parse_max_tokens(value)?,
        stream: parse_stream(value),
        sampling: parse_sampling(value)?,
        stop: parse_stop(value)?,
        logprobs,
        top_logprobs,
    })
}

/// Lê `max_tokens` (ou `max_completion_tokens`), com padrão 64.
fn parse_max_tokens(value: &Value) -> Result<usize, ApiError> {
    let raw = value
        .get("max_tokens")
        .or_else(|| value.get("max_completion_tokens"));
    match raw {
        None | Some(Value::Null) => Ok(64),
        Some(item) => {
            let number = item.as_u64().ok_or_else(|| {
                ApiError::BadRequest("max_tokens precisa ser inteiro >= 0".to_owned())
            })?;
            usize::try_from(number)
                .map_err(|_| ApiError::BadRequest("max_tokens excede usize".to_owned()))
        }
    }
}

/// Lê `stream` (booleano, padrão `false`).
fn parse_stream(value: &Value) -> bool {
    value
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Lê os parâmetros de amostragem aceitos pela API (incluindo extensões).
fn parse_sampling(value: &Value) -> Result<SamplingParams, ApiError> {
    let mut params = SamplingParams::default();
    if let Some(item) = value.get("temperature") {
        params.temperature = parse_f32(item, "temperature")?;
    }
    if let Some(item) = value.get("top_p") {
        params.top_p = parse_f32(item, "top_p")?;
    }
    if let Some(item) = value.get("top_k") {
        let number = item
            .as_u64()
            .ok_or_else(|| ApiError::BadRequest("top_k precisa ser inteiro >= 0".to_owned()))?;
        params.top_k = usize::try_from(number)
            .map_err(|_| ApiError::BadRequest("top_k excede usize".to_owned()))?;
    }
    if let Some(item) = value.get("min_p") {
        params.min_p = parse_f32(item, "min_p")?;
    }
    if let Some(item) = value
        .get("repeat_penalty")
        .or_else(|| value.get("repetition_penalty"))
    {
        params.repetition_penalty = parse_f32(item, "repeat_penalty")?;
    }
    if let Some(item) = value.get("frequency_penalty") {
        params.frequency_penalty = parse_f32(item, "frequency_penalty")?;
    }
    if let Some(item) = value.get("presence_penalty") {
        params.presence_penalty = parse_f32(item, "presence_penalty")?;
    }
    if let Some(item) = value.get("seed") {
        params.seed = item
            .as_u64()
            .ok_or_else(|| ApiError::BadRequest("seed precisa ser inteiro >= 0".to_owned()))?;
    }
    params
        .validate()
        .map_err(|err| ApiError::BadRequest(err.to_string()))?;
    Ok(params)
}

/// Lê `logprobs`/`top_logprobs` (até 20 candidatos).
///
/// Em chat, `logprobs` é booleano; em completions também aceita inteiro
/// (quantidade de candidatos, como na API OpenAI).
fn parse_logprobs(value: &Value, allow_count: bool) -> Result<(bool, usize), ApiError> {
    let top = match value.get("top_logprobs") {
        None | Some(Value::Null) => 0,
        Some(item) => {
            let number = item.as_u64().ok_or_else(|| {
                ApiError::BadRequest("top_logprobs precisa ser inteiro >= 0".to_owned())
            })?;
            let count = usize::try_from(number)
                .map_err(|_| ApiError::BadRequest("top_logprobs excede usize".to_owned()))?;
            if count > 20 {
                return Err(ApiError::BadRequest(
                    "top_logprobs aceita no máximo 20".to_owned(),
                ));
            }
            count
        }
    };
    let raw = value.get("logprobs");
    match raw {
        None | Some(Value::Null) => {
            if top > 0 {
                return Err(ApiError::BadRequest(
                    "top_logprobs exige logprobs=true".to_owned(),
                ));
            }
            Ok((false, 0))
        }
        Some(Value::Bool(flag)) => {
            if *flag {
                Ok((true, top))
            } else if top > 0 {
                Err(ApiError::BadRequest(
                    "top_logprobs exige logprobs=true".to_owned(),
                ))
            } else {
                Ok((false, 0))
            }
        }
        Some(item) if allow_count => {
            let number = item.as_u64().ok_or_else(|| {
                ApiError::BadRequest("logprobs precisa ser booleano ou inteiro >= 0".to_owned())
            })?;
            let count = usize::try_from(number)
                .map_err(|_| ApiError::BadRequest("logprobs excede usize".to_owned()))?;
            if count > 20 {
                return Err(ApiError::BadRequest(
                    "logprobs aceita no máximo 20".to_owned(),
                ));
            }
            Ok((count > 0, if count > 0 { count } else { 0 }))
        }
        Some(_) => Err(ApiError::BadRequest(
            "logprobs precisa ser booleano".to_owned(),
        )),
    }
}

/// Lê `stop`: string ou array de até 4 strings.
fn parse_stop(value: &Value) -> Result<Vec<String>, ApiError> {
    let Some(item) = value.get("stop").filter(|item| !item.is_null()) else {
        return Ok(Vec::new());
    };
    let stops: Vec<String> = match item {
        Value::String(text) => vec![text.clone()],
        Value::Array(items) => {
            let mut stops = Vec::with_capacity(items.len());
            for entry in items {
                let text = entry.as_str().ok_or_else(|| {
                    ApiError::BadRequest("stop precisa conter strings".to_owned())
                })?;
                stops.push(text.to_owned());
            }
            stops
        }
        _ => {
            return Err(ApiError::BadRequest(
                "stop precisa ser string ou array de strings".to_owned(),
            ));
        }
    };
    let stops: Vec<String> = stops.into_iter().filter(|stop| !stop.is_empty()).collect();
    if stops.len() > 4 {
        return Err(ApiError::BadRequest(
            "stop aceita no máximo 4 sequências".to_owned(),
        ));
    }
    Ok(stops)
}

/// Lê um número JSON como `f32`.
fn parse_f32(item: &Value, name: &str) -> Result<f32, ApiError> {
    let number = item
        .as_f64()
        .ok_or_else(|| ApiError::BadRequest(format!("{name} precisa ser numérico")))?;
    Ok(number as f32)
}

/// Razão de término OpenAI a partir da quantidade gerada.
pub(crate) fn finish_reason(generated: usize, max_tokens: usize) -> &'static str {
    if generated >= max_tokens {
        "length"
    } else {
        "stop"
    }
}

/// Valida o tamanho do prompt contra o contexto do servidor.
pub(crate) fn check_context(
    prompt_len: usize,
    max_tokens: usize,
    context: usize,
) -> Result<(), ApiError> {
    let needed = prompt_len
        .checked_add(max_tokens)
        .ok_or_else(|| ApiError::BadRequest("prompt + max_tokens excede usize".to_owned()))?;
    if needed > context {
        return Err(ApiError::BadRequest(format!(
            "contexto insuficiente: prompt={prompt_len} max_tokens={max_tokens} contexto={context}"
        )));
    }
    Ok(())
}

/// Segundos desde a época Unix (0 se o relógio estiver antes de 1970).
pub(crate) fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "params_tests.rs"]
mod tests;
