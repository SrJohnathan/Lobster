//! Handlers da API compatível com OpenAI (`/v1/chat/completions`, `/v1/completions`).

use std::io;
use std::net::TcpStream;
use std::sync::atomic::Ordering;

use lobster_llm_runtime::GenerationConfig;
use serde_json::{Value, json};

use crate::http;
use crate::params::{self, ApiError};
use crate::server::ServerState;

/// Trata `POST /v1/chat/completions`.
pub(crate) fn handle_chat_completions(
    state: &ServerState,
    body: &[u8],
    stream: &mut TcpStream,
) -> io::Result<()> {
    match chat_impl(state, body, stream) {
        Ok(()) => Ok(()),
        Err(ApiError::BadRequest(message)) => http::write_error(stream, 400, &message),
        Err(ApiError::Internal(message)) => http::write_error(stream, 500, &message),
        Err(ApiError::Io(err)) => Err(err),
    }
}

/// Trata `POST /v1/completions`.
pub(crate) fn handle_completions(
    state: &ServerState,
    body: &[u8],
    stream: &mut TcpStream,
) -> io::Result<()> {
    match completions_impl(state, body, stream) {
        Ok(()) => Ok(()),
        Err(ApiError::BadRequest(message)) => http::write_error(stream, 400, &message),
        Err(ApiError::Internal(message)) => http::write_error(stream, 500, &message),
        Err(ApiError::Io(err)) => Err(err),
    }
}

/// Resposta de `GET /v1/models`.
pub(crate) fn models_response(state: &ServerState) -> Value {
    json!({
        "object": "list",
        "data": [{
            "id": state.model_name,
            "object": "model",
            "created": state.created,
            "owned_by": "lobster",
        }]
    })
}

/// Decodifica o corpo JSON ou devolve erro 400.
fn parse_body(body: &[u8]) -> Result<Value, ApiError> {
    serde_json::from_slice(body)
        .map_err(|err| ApiError::BadRequest(format!("JSON inválido: {err}")))
}

/// Nome do modelo: o do pedido ou o nome padrão do servidor.
fn model_name(value: &Value, state: &ServerState) -> String {
    value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&state.model_name)
        .to_owned()
}

/// Implementação de chat completions (streaming e não streaming).
fn chat_impl(state: &ServerState, body: &[u8], stream: &mut TcpStream) -> Result<(), ApiError> {
    let value = parse_body(body)?;
    let request = params::parse_chat_request(&value)?;
    let model = model_name(&value, state);
    let rendered = state
        .template
        .render(&request.messages, true)
        .map_err(|err| ApiError::BadRequest(err.to_string()))?;
    let prompt_ids = state
        .tokenizer
        .encode(&rendered, true)
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    if prompt_ids.is_empty() {
        return Err(ApiError::BadRequest(
            "o prompt não produziu tokens".to_owned(),
        ));
    }
    params::check_context(prompt_ids.len(), request.max_tokens, state.context)?;
    let mut session = state
        .runtime
        .new_session(state.context)
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    let config = GenerationConfig {
        max_new_tokens: request.max_tokens,
        sampling: request.sampling.clone(),
        eos_token: state.tokenizer.eos_token_id(),
    };
    let id = format!(
        "chatcmpl-{:x}",
        state.next_id.fetch_add(1, Ordering::Relaxed)
    );
    let created = params::now_secs();

    if request.stream {
        http::start_sse(stream)?;
        let first = json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
        });
        if http::write_sse_data(stream, &first).is_err() {
            return Ok(());
        }
        let mut generated = Vec::new();
        let mut printed = String::new();
        let mut write_failed = false;
        let result = state
            .runtime
            .generate(&mut session, &prompt_ids, &config, |token| {
                generated.push(token);
                let text = state.tokenizer.decode(&generated).unwrap_or_default();
                let delta = text.strip_prefix(&printed).unwrap_or("").to_owned();
                printed = text;
                if !delta.is_empty() {
                    let chunk = json!({
                        "id": id, "object": "chat.completion.chunk", "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]
                    });
                    if http::write_sse_data(stream, &chunk).is_err() {
                        write_failed = true;
                        return false;
                    }
                }
                true
            });
        if write_failed {
            return Ok(());
        }
        if let Err(err) = result {
            let _ = http::write_error(stream, 500, &err.to_string());
            return Ok(());
        }
        let last = json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": params::finish_reason(generated.len(), request.max_tokens)}]
        });
        let _ = http::write_sse_data(stream, &last);
        let _ = http::write_sse_done(stream);
        return Ok(());
    }

    let mut generated = Vec::new();
    state
        .runtime
        .generate(&mut session, &prompt_ids, &config, |token| {
            generated.push(token);
            true
        })
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    let text = state
        .tokenizer
        .decode(&generated)
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    let response = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": params::finish_reason(generated.len(), request.max_tokens),
        }],
        "usage": {
            "prompt_tokens": prompt_ids.len(),
            "completion_tokens": generated.len(),
            "total_tokens": prompt_ids.len() + generated.len(),
        }
    });
    http::write_json(stream, 200, &response)?;
    Ok(())
}

/// Implementação de text completions (streaming e não streaming).
fn completions_impl(
    state: &ServerState,
    body: &[u8],
    stream: &mut TcpStream,
) -> Result<(), ApiError> {
    let value = parse_body(body)?;
    let request = params::parse_completion_request(&value)?;
    let model = model_name(&value, state);
    let prompt_ids = state
        .tokenizer
        .encode(&request.prompt, true)
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    if prompt_ids.is_empty() {
        return Err(ApiError::BadRequest(
            "o prompt não produziu tokens".to_owned(),
        ));
    }
    params::check_context(prompt_ids.len(), request.max_tokens, state.context)?;
    let mut session = state
        .runtime
        .new_session(state.context)
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    let config = GenerationConfig {
        max_new_tokens: request.max_tokens,
        sampling: request.sampling.clone(),
        eos_token: state.tokenizer.eos_token_id(),
    };
    let id = format!("cmpl-{:x}", state.next_id.fetch_add(1, Ordering::Relaxed));
    let created = params::now_secs();

    if request.stream {
        http::start_sse(stream)?;
        let mut generated = Vec::new();
        let mut printed = String::new();
        let mut write_failed = false;
        let result = state
            .runtime
            .generate(&mut session, &prompt_ids, &config, |token| {
                generated.push(token);
                let text = state.tokenizer.decode(&generated).unwrap_or_default();
                let delta = text.strip_prefix(&printed).unwrap_or("").to_owned();
                printed = text;
                if !delta.is_empty() {
                    let chunk = json!({
                        "id": id, "object": "text_completion", "created": created,
                        "model": model,
                        "choices": [{"text": delta, "index": 0, "logprobs": null, "finish_reason": null}]
                    });
                    if http::write_sse_data(stream, &chunk).is_err() {
                        write_failed = true;
                        return false;
                    }
                }
                true
            });
        if write_failed {
            return Ok(());
        }
        if let Err(err) = result {
            let _ = http::write_error(stream, 500, &err.to_string());
            return Ok(());
        }
        let last = json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"text": "", "index": 0, "logprobs": null, "finish_reason": params::finish_reason(generated.len(), request.max_tokens)}]
        });
        let _ = http::write_sse_data(stream, &last);
        let _ = http::write_sse_done(stream);
        return Ok(());
    }

    let mut generated = Vec::new();
    state
        .runtime
        .generate(&mut session, &prompt_ids, &config, |token| {
            generated.push(token);
            true
        })
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    let text = state
        .tokenizer
        .decode(&generated)
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    let response = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "text": text,
            "index": 0,
            "logprobs": null,
            "finish_reason": params::finish_reason(generated.len(), request.max_tokens),
        }],
        "usage": {
            "prompt_tokens": prompt_ids.len(),
            "completion_tokens": generated.len(),
            "total_tokens": prompt_ids.len() + generated.len(),
        }
    });
    http::write_json(stream, 200, &response)?;
    Ok(())
}
