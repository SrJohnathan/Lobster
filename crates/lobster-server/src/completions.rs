//! Handler de `POST /v1/completions` (JSON e SSE streaming).

use std::net::TcpStream;
use std::sync::atomic::Ordering;

use lobster_llm_runtime::{GenerationConfig, GenerationTimer, SampledToken, StopSequences};
use serde_json::json;

use crate::api;
use crate::http;
use crate::params::{self, ApiError};
use crate::server::ServerState;

/// Implementação de text completions.
pub(crate) fn handle(
    state: &ServerState,
    body: &[u8],
    stream: &mut TcpStream,
) -> Result<(), ApiError> {
    let value = api::parse_body(body)?;
    let request = params::parse_completion_request(&value)?;
    let model = api::model_name(&value, state);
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
        eos_tokens: state.tokenizer.eog_token_ids(),
    };
    let mut stops = StopSequences::new(request.stop.clone())
        .map_err(|err| ApiError::BadRequest(err.to_string()))?;
    let id = format!("cmpl-{:x}", state.next_id.fetch_add(1, Ordering::Relaxed));
    let created = params::now_secs();
    let timer = GenerationTimer::start();

    if request.stream {
        return stream_completion(
            state,
            &mut session,
            &prompt_ids,
            &config,
            &mut stops,
            &id,
            &model,
            created,
            request.max_tokens,
            prompt_ids.len(),
            request.logprobs,
            request.top_logprobs,
            timer,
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
        completion_logprobs(state, &sampled_tokens)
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
    let finish = if stopped {
        "stop"
    } else {
        params::finish_reason(generated.len(), request.max_tokens)
    };
    let response = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "text": text,
            "index": 0,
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

// Monta o objeto `logprobs` de text completions.
fn completion_logprobs(
    state: &ServerState,
    sampled: &[lobster_llm_runtime::SampledToken],
) -> serde_json::Value {
    let mut tokens = Vec::with_capacity(sampled.len());
    let mut token_logprobs = Vec::with_capacity(sampled.len());
    let mut top_logprobs = Vec::with_capacity(sampled.len());
    let mut text_offset = Vec::with_capacity(sampled.len());
    let mut offset = 0usize;
    for item in sampled {
        let text = state.tokenizer.decode(&[item.token]).unwrap_or_default();
        text_offset.push(offset);
        offset += text.len();
        tokens.push(text);
        token_logprobs.push(item.logprob);
        let mut map = serde_json::Map::new();
        for &(id, logprob) in &item.top_logprobs {
            let top_text = state.tokenizer.decode(&[id]).unwrap_or_default();
            map.insert(top_text, json!(logprob));
        }
        top_logprobs.push(serde_json::Value::Object(map));
    }
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

// Logprobs de streaming de um token no formato de completions.
fn stream_completion_logprobs(
    state: &ServerState,
    sampled: &SampledToken,
    offset: usize,
) -> serde_json::Value {
    let value = completion_logprobs(state, std::slice::from_ref(sampled));
    let text = value["tokens"][0].clone();
    json!({
        "tokens": [text],
        "token_logprobs": [sampled.logprob],
        "top_logprobs": [value["top_logprobs"][0].clone()],
        "text_offset": [offset],
    })
}

/// Envia a resposta em SSE, respeitando sequências de parada.
#[allow(clippy::too_many_arguments)]
fn stream_completion(
    state: &ServerState,
    session: &mut lobster_llm_runtime::Session,
    prompt_ids: &[u32],
    config: &GenerationConfig,
    stops: &mut StopSequences,
    id: &str,
    model: &str,
    created: u64,
    max_tokens: usize,
    prompt_tokens: usize,
    logprobs: bool,
    top_logprobs: usize,
    mut timer: GenerationTimer,
    stream: &mut TcpStream,
) -> Result<(), ApiError> {
    http::start_sse(stream)?;
    let mut generated = Vec::new();
    let mut last_text = String::new();
    let mut stopped = false;
    let mut write_failed = false;
    let mut offset = 0usize;
    let mut process = |token: u32, sampled: Option<&SampledToken>| -> bool {
        timer.on_token();
        generated.push(token);
        let token_text = state.tokenizer.decode(&[token]).unwrap_or_default();
        let token_offset = offset;
        offset += token_text.len();
        last_text = state.tokenizer.decode(&generated).unwrap_or_default();
        let (delta, hit) = stops.process(&last_text);
        if !delta.is_empty() {
            let token_logprobs = sampled
                .map(|item| stream_completion_logprobs(state, item, token_offset))
                .unwrap_or(serde_json::Value::Null);
            let chunk = json!({
                "id": id, "object": "text_completion", "created": created,
                "model": model,
                "choices": [{"text": delta, "index": 0, "logprobs": token_logprobs, "finish_reason": null}]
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
    };
    let result = if logprobs {
        state
            .runtime
            .generate_with_logprobs(session, prompt_ids, config, top_logprobs, |sampled| {
                process(sampled.token, Some(sampled))
            })
    } else {
        state
            .runtime
            .generate(session, prompt_ids, config, |token| process(token, None))
    };
    drop(process);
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
            "id": id, "object": "text_completion", "created": created,
            "model": model,
            "choices": [{"text": tail, "index": 0, "logprobs": null, "finish_reason": null}]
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
    let timings = timer.finish(prompt_tokens, generated.len());
    let last = json!({
        "id": id, "object": "text_completion", "created": created, "model": model,
        "choices": [{"text": "", "index": 0, "logprobs": null, "finish_reason": finish}],
        "timings": crate::timings::timings_json(&timings)
    });
    let _ = http::write_sse_data(stream, &last);
    let _ = http::write_sse_done(stream);
    Ok(())
}
