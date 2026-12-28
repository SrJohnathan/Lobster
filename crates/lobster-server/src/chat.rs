//! Handler de `POST /v1/chat/completions` (JSON e SSE streaming).

use std::net::TcpStream;
use std::sync::atomic::Ordering;

use lobster_llm_runtime::{GenerationConfig, StopSequences};
use serde_json::json;

use crate::api;
use crate::http;
use crate::params::{self, ApiError};
use crate::server::ServerState;

/// Implementação de chat completions.
pub(crate) fn handle(
    state: &ServerState,
    body: &[u8],
    stream: &mut TcpStream,
) -> Result<(), ApiError> {
    let value = api::parse_body(body)?;
    let request = params::parse_chat_request(&value)?;
    let model = api::model_name(&value, state);
    let rendered = state
        .template
        .render_with_options(&request.messages, true, &request.render)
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
    let mut stops = StopSequences::new(request.stop.clone())
        .map_err(|err| ApiError::BadRequest(err.to_string()))?;
    let id = format!(
        "chatcmpl-{:x}",
        state.next_id.fetch_add(1, Ordering::Relaxed)
    );
    let created = params::now_secs();

    if request.stream {
        if request.logprobs {
            return Err(ApiError::BadRequest(
                "logprobs com streaming ainda não suportado".to_owned(),
            ));
        }
        return stream_chat(
            state,
            &mut session,
            &prompt_ids,
            &config,
            &mut stops,
            &id,
            &model,
            created,
            request.max_tokens,
            stream,
        );
    }

    let mut generated = Vec::new();
    let mut sampled_tokens = Vec::new();
    if request.logprobs {
        state
            .runtime
            .generate_with_logprobs(
                &mut session,
                &prompt_ids,
                &config,
                request.top_logprobs,
                |sampled| {
                    generated.push(sampled.token);
                    sampled_tokens.push(sampled.clone());
                    let text = state.tokenizer.decode(&generated).unwrap_or_default();
                    stops.find(&text).is_none()
                },
            )
            .map_err(|err| ApiError::Internal(err.to_string()))?;
    } else {
        state
            .runtime
            .generate(&mut session, &prompt_ids, &config, |token| {
                generated.push(token);
                let text = state.tokenizer.decode(&generated).unwrap_or_default();
                stops.find(&text).is_none()
            })
            .map_err(|err| ApiError::Internal(err.to_string()))?;
    }
    let logprobs = if request.logprobs {
        json!({"content": chat_logprobs(state, &sampled_tokens)})
    } else {
        serde_json::Value::Null
    };
    let mut text = state
        .tokenizer
        .decode(&generated)
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    let stopped = if let Some(index) = stops.find(&text) {
        text.truncate(index);
        true
    } else {
        false
    };
    let parsed = crate::chat_output::parse(&text);
    let finish = if stopped {
        "stop"
    } else if !parsed.tool_calls.is_empty() {
        "tool_calls"
    } else {
        params::finish_reason(generated.len(), request.max_tokens)
    };
    let mut message = json!({
        "role": "assistant",
        "content": parsed.content,
        "reasoning_content": parsed.reasoning,
    });
    if !parsed.tool_calls.is_empty() {
        message["tool_calls"] = json!(parsed.tool_calls);
    }
    let response = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "logprobs": logprobs,
            "finish_reason": finish,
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

// Monta a lista `content` de logprobs do chat.
fn chat_logprobs(
    state: &ServerState,
    sampled: &[lobster_llm_runtime::SampledToken],
) -> Vec<serde_json::Value> {
    sampled
        .iter()
        .map(|item| {
            let token = state.tokenizer.decode(&[item.token]).unwrap_or_default();
            let top: Vec<serde_json::Value> = item
                .top_logprobs
                .iter()
                .map(|&(id, logprob)| {
                    let text = state.tokenizer.decode(&[id]).unwrap_or_default();
                    json!({"token": text, "logprob": logprob})
                })
                .collect();
            json!({
                "token": token,
                "logprob": item.logprob,
                "top_logprobs": top,
            })
        })
        .collect()
}

/// Envia a resposta em SSE, respeitando sequências de parada.
#[allow(clippy::too_many_arguments)]
fn stream_chat(
    state: &ServerState,
    session: &mut lobster_llm_runtime::Session,
    prompt_ids: &[u32],
    config: &GenerationConfig,
    stops: &mut StopSequences,
    id: &str,
    model: &str,
    created: u64,
    max_tokens: usize,
    stream: &mut TcpStream,
) -> Result<(), ApiError> {
    http::start_sse(stream)?;
    let first = json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
    });
    if http::write_sse_data(stream, &first).is_err() {
        return Ok(());
    }
    let mut generated = Vec::new();
    let mut last_text = String::new();
    let mut stopped = false;
    let mut write_failed = false;
    let result = state
        .runtime
        .generate(session, prompt_ids, config, |token| {
            generated.push(token);
            last_text = state.tokenizer.decode(&generated).unwrap_or_default();
            let (delta, hit) = stops.process(&last_text);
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
            if hit {
                stopped = true;
                return false;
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
    let tail = stops.flush(&last_text);
    if !tail.is_empty() {
        let chunk = json!({
            "id": id, "object": "chat.completion.chunk", "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": null}]
        });
        if http::write_sse_data(stream, &chunk).is_err() {
            return Ok(());
        }
    }
    let finish = if stopped {
        "stop"
    } else {
        params::finish_reason(generated.len(), max_tokens)
    };
    let last = json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]
    });
    let _ = http::write_sse_data(stream, &last);
    let _ = http::write_sse_done(stream);
    Ok(())
}
