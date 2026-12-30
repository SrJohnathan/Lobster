//! Parsing de mensagens e opções do template de chat (tools/raciocínio).

use lobster_llm_runtime::{
    ChatMessage, ChatRenderOptions, ReasoningEffort, Role, ToolCall, ToolDefinition,
};
use serde_json::{Map, Value, json};

use crate::params::ApiError;

// Converte um objeto JSON em pares (nome, valor) preservando ordem.
fn object_arguments(map: &Map<String, Value>) -> Vec<(String, Value)> {
    map.iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

// Lê os argumentos de uma chamada (objeto ou string JSON de objeto).
fn parse_arguments(value: Option<&Value>) -> Result<Vec<(String, Value)>, ApiError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Object(map)) => Ok(object_arguments(map)),
        Some(Value::String(text)) => {
            let parsed: Value = serde_json::from_str(text).map_err(|_| {
                ApiError::BadRequest("arguments precisa ser objeto ou JSON de objeto".to_owned())
            })?;
            let map = parsed.as_object().ok_or_else(|| {
                ApiError::BadRequest("arguments precisa ser objeto JSON".to_owned())
            })?;
            Ok(object_arguments(map))
        }
        Some(_) => Err(ApiError::BadRequest(
            "arguments precisa ser objeto ou JSON de objeto".to_owned(),
        )),
    }
}

// Lê as chamadas de ferramenta de uma mensagem do assistente.
fn parse_tool_calls(item: &Value, index: usize) -> Result<Vec<ToolCall>, ApiError> {
    let Some(raw) = item.get("tool_calls").filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let array = raw.as_array().ok_or_else(|| {
        ApiError::BadRequest(format!("messages[{index}].tool_calls precisa ser array"))
    })?;
    let mut calls = Vec::with_capacity(array.len());
    for entry in array {
        let function = entry.get("function").unwrap_or(entry);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ApiError::BadRequest(format!("messages[{index}].tool_calls sem nome de função"))
            })?
            .to_owned();
        let id = entry.get("id").and_then(Value::as_str).map(str::to_owned);
        let arguments = parse_arguments(function.get("arguments"))?;
        calls.push(ToolCall {
            id,
            name,
            arguments,
        });
    }
    Ok(calls)
}

/// Converte um elemento de `messages` em [`ChatMessage`].
///
/// `content` pode ser string ou array de partes (`text` e `image_url` com data
/// URL base64 PNG/JPEG). Uma parte de imagem vira o marcador `<image>` no
/// texto e seus bytes são gravados em `image`; só uma imagem por requisição é
/// aceita.
pub(crate) fn parse_message(
    item: &Value,
    index: usize,
    image: &mut Option<Vec<u8>>,
) -> Result<ChatMessage, ApiError> {
    let role = item
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::BadRequest(format!("messages[{index}].role ausente")))?;
    let role = match role {
        "system" | "developer" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => {
            return Err(ApiError::BadRequest(format!(
                "messages[{index}].role desconhecido: {other}"
            )));
        }
    };
    let content = match item.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parse_content_parts(parts, index, role, image)?,
        None | Some(Value::Null) if role == Role::Assistant => String::new(),
        None | Some(Value::Null) if role == Role::Tool => String::new(),
        _ => {
            return Err(ApiError::BadRequest(format!(
                "messages[{index}].content precisa ser string ou array de partes"
            )));
        }
    };
    let mut message = ChatMessage::new(role, content);
    if role == Role::Assistant {
        let reasoning = item
            .get("reasoning_content")
            .or_else(|| item.get("reasoning"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(reasoning) = reasoning {
            message = message.with_reasoning(reasoning);
        }
        let calls = parse_tool_calls(item, index)?;
        if !calls.is_empty() {
            message = message.with_tool_calls(calls);
        }
    }
    if role == Role::Tool
        && let Some(id) = item.get("tool_call_id").and_then(Value::as_str)
    {
        message = message.with_tool_call_id(id);
    }
    Ok(message)
}

// Converte as partes de `content` em texto, inserindo `<image>` na imagem.
fn parse_content_parts(
    parts: &[Value],
    index: usize,
    role: Role,
    image: &mut Option<Vec<u8>>,
) -> Result<String, ApiError> {
    let mut text = String::new();
    for (part_index, part) in parts.iter().enumerate() {
        let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "text" => {
                let piece = part.get("text").and_then(Value::as_str).ok_or_else(|| {
                    ApiError::BadRequest(format!(
                        "messages[{index}].content[{part_index}].text ausente"
                    ))
                })?;
                text.push_str(piece);
            }
            "image_url" => {
                if role != Role::User {
                    return Err(ApiError::BadRequest(format!(
                        "messages[{index}]: imagem permitida apenas em mensagem do usuário"
                    )));
                }
                if image.is_some() {
                    return Err(ApiError::BadRequest(
                        "apenas uma imagem por requisição".to_owned(),
                    ));
                }
                let url = part
                    .get("image_url")
                    .and_then(|value| value.get("url").or(Some(value)))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ApiError::BadRequest(format!(
                            "messages[{index}].content[{part_index}].image_url.url ausente"
                        ))
                    })?;
                *image = Some(decode_image_url(url)?);
                text.push_str(lobster_llm_runtime::VISION_MARKER);
            }
            other => {
                return Err(ApiError::BadRequest(format!(
                    "messages[{index}].content[{part_index}]: tipo de parte não suportado: {other}"
                )));
            }
        }
    }
    Ok(text)
}

// Valida uma data URL `data:image/png|jpeg;base64,...` e decodifica os bytes.
fn decode_image_url(url: &str) -> Result<Vec<u8>, ApiError> {
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(ApiError::BadRequest(
            "URL http de imagem não é suportada; use data URL base64".to_owned(),
        ));
    }
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(ApiError::BadRequest(
            "image_url precisa ser data URL base64 (data:image/png|jpeg;base64,...)".to_owned(),
        ));
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(ApiError::BadRequest(
            "data URL de imagem sem vírgula separadora".to_owned(),
        ));
    };
    let mime = meta.split(';').next().unwrap_or("").to_ascii_lowercase();
    let is_base64 = meta
        .split(';')
        .skip(1)
        .any(|part| part.eq_ignore_ascii_case("base64"));
    if !matches!(mime.as_str(), "image/png" | "image/jpeg") || !is_base64 {
        return Err(ApiError::BadRequest(
            "data URL de imagem exige PNG ou JPEG em base64".to_owned(),
        ));
    }
    let bytes = crate::base64::decode(payload)
        .map_err(|err| ApiError::BadRequest(format!("data URL de imagem inválida: {err}")))?;
    Ok(bytes)
}

// Lê a lista de tools no formato OpenAI.
fn parse_tools(value: &Value) -> Result<Vec<ToolDefinition>, ApiError> {
    let Some(raw) = value.get("tools").filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let array = raw
        .as_array()
        .ok_or_else(|| ApiError::BadRequest("tools precisa ser array".to_owned()))?;
    let mut tools = Vec::with_capacity(array.len());
    for entry in array {
        let function = entry.get("function").unwrap_or(entry);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::BadRequest("tool sem nome".to_owned()))?
            .to_owned();
        let description = function
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = function
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        tools.push(ToolDefinition {
            name,
            description,
            parameters,
        });
    }
    Ok(tools)
}

/// Lê `tools`, `reasoning_effort`, `enable_thinking` e `preserve_thinking`.
pub(crate) fn parse_render_options(value: &Value) -> Result<ChatRenderOptions, ApiError> {
    let reasoning_effort = match value
        .get("reasoning_effort")
        .filter(|value| !value.is_null())
    {
        None => None,
        Some(Value::String(text)) => Some(match text.as_str() {
            "xhigh" => ReasoningEffort::XHigh,
            "high" => ReasoningEffort::High,
            "low" => ReasoningEffort::Low,
            "off" => ReasoningEffort::Off,
            other => {
                return Err(ApiError::BadRequest(format!(
                    "reasoning_effort inválido: {other}"
                )));
            }
        }),
        Some(_) => {
            return Err(ApiError::BadRequest(
                "reasoning_effort precisa ser string".to_owned(),
            ));
        }
    };
    let enable_thinking = match value
        .get("enable_thinking")
        .filter(|value| !value.is_null())
    {
        None => None,
        Some(Value::Bool(flag)) => Some(*flag),
        Some(_) => {
            return Err(ApiError::BadRequest(
                "enable_thinking precisa ser booleano".to_owned(),
            ));
        }
    };
    let preserve_thinking = match value
        .get("preserve_thinking")
        .filter(|value| !value.is_null())
    {
        None => true,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            return Err(ApiError::BadRequest(
                "preserve_thinking precisa ser booleano".to_owned(),
            ));
        }
    };
    Ok(ChatRenderOptions {
        reasoning_effort,
        enable_thinking,
        preserve_thinking,
        tools: parse_tools(value)?,
    })
}
