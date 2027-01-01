//! Handler de `POST /v1/chat/completions` (JSON e SSE streaming).

use std::net::TcpStream;
use std::sync::atomic::Ordering;

use lobster_llm_runtime::{GenerationConfig, GenerationTimer, SampledToken, StopSequences};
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
    let mut session = state
        .runtime
        .new_session(state.context)
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    let timer = GenerationTimer::start();
    let (prompt_ids, prompt_tokens, has_image) = crate::chat_vision::prepare_prompt(
        state,
        &rendered,
        request.image,
        request.max_tokens,
        &mut session,
    )?;
    // O caminho de imagem já pré-preenche a sessão; no texto, reusa o prefixo
    // do turno anterior quando o novo prompt o estende e depois pré-preenche
    // só o sufixo. O instantâneo fica no fim do prompt, antes da geração.
    let mut snapshot = None;
    if !has_image {
        let (mut reused, prefix_len) = match state.prefix.take_matching(&prompt_ids) {
            Some(mut matched) => {
                state
                    .runtime
                    .restore_prefix(&mut matched.session, &matched.snapshot)
                    .map_err(|err| ApiError::Internal(err.to_string()))?;
                (matched.session, matched.prefix_len)
            }
            None => (session, 0),
        };
        state
            .runtime
            .forward(&mut reused, &prompt_ids[prefix_len..])
            .map_err(|err| ApiError::Internal(err.to_string()))?;
        session = reused;
        snapshot = Some(
            state
                .runtime
                .snapshot_prefix(&mut session)
                .map_err(|err| ApiError::Internal(err.to_string()))?,
        );
    }
    let config = GenerationConfig {
        max_new_tokens: request.max_tokens,
        sampling: request.sampling.clone(),
        eos_tokens: state.tokenizer.eog_token_ids(),
    };
    let mut stops = StopSequences::new(request.stop.clone())
        .map_err(|err| ApiError::BadRequest(err.to_string()))?;
    let id = format!(
        "chatcmpl-{:x}",
        state.next_id.fetch_add(1, Ordering::Relaxed)
    );
    let created = params::now_secs();
    let thinking_open = state.template == lobster_llm_runtime::ChatTemplate::Qwen4
        && request
            .render
            .resolved_effort()
            .map_err(|err| ApiError::BadRequest(err.to_string()))?
            != lobster_llm_runtime::ReasoningEffort::Off;

    if request.stream {
        let result = stream_chat(
            state,
            &mut session,
            &prompt_ids,
            true,
            &config,
            &mut stops,
            &id,
            &model,
            created,
            request.max_tokens,
            prompt_tokens,
            thinking_open,
            request.logprobs,
            request.top_logprobs,
            timer,
            stream,
        );
        if let Some(snapshot) = snapshot {
            state.prefix.store(prompt_ids.clone(), session, snapshot);
        }
        return result;
    }

    let mut generated = Vec::new();
    let mut sampled_tokens = Vec::new();
    if request.logprobs {
        crate::chat_vision::run_generate_with_logprobs(
            state,
            &mut session,
            &prompt_ids,
            true,
            &config,
            request.top_logprobs,
            |sampled| {
                generated.push(sampled.token);
                sampled_tokens.push(sampled.clone());
                let text = decode_generated(state, &generated);
                stops.find(&text).is_none()
            },
        )
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    } else {
        crate::chat_vision::run_generate(
            state,
            &mut session,
            &prompt_ids,
            true,
            &config,
            |token| {
                generated.push(token);
                let text = decode_generated(state, &generated);
                stops.find(&text).is_none()
            },
        )
        .map_err(|err| ApiError::Internal(err.to_string()))?;
    }
    if let Some(snapshot) = snapshot {
        state.prefix.store(prompt_ids.clone(), session, snapshot);
    }
    let logprobs = if request.logprobs {
        json!({"content": chat_logprobs(state, &sampled_tokens)})
    } else {
        serde_json::Value::Null
    };
    let mut text = decode_generated(state, &generated);
    let stopped = if let Some(index) = stops.find(&text) {
        text.truncate(index);
        true
    } else {
        false
    };
    let parsed = crate::chat_output::parse(&text, thinking_open);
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
            "prompt_tokens": prompt_tokens,
            "completion_tokens": generated.len(),
            "total_tokens": prompt_tokens + generated.len(),
        }
    });
    http::write_json(stream, 200, &response)?;
    Ok(())
}

// Decodifica texto gerado mantendo os marcadores de controle do Qwen4.
fn decode_generated(state: &ServerState, ids: &[u32]) -> String {
    let decoded = if state.template == lobster_llm_runtime::ChatTemplate::Qwen4 {
        state.tokenizer.decode_preserving_special(ids)
    } else {
        state.tokenizer.decode(ids)
    };
    decoded.unwrap_or_default()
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

// Envia pedaços classificados como `reasoning_content` ou `content`.
#[allow(clippy::too_many_arguments)]
fn write_pieces(
    stream: &mut TcpStream,
    pieces: Vec<crate::chat_output::DeltaPiece>,
    id: &str,
    model: &str,
    created: u64,
    tool_index: &mut usize,
    saw_tool: &mut bool,
    logprobs: Option<&serde_json::Value>,
) -> bool {
    for piece in pieces {
        let delta = match piece {
            crate::chat_output::DeltaPiece::Reasoning(text) => json!({"reasoning_content": text}),
            crate::chat_output::DeltaPiece::Content(text) => json!({"content": text}),
            crate::chat_output::DeltaPiece::ToolCall(mut call) => {
                call["index"] = json!(*tool_index);
                *tool_index += 1;
                *saw_tool = true;
                json!({"tool_calls": [call]})
            }
        };
        let chunk = json!({
            "id": id, "object": "chat.completion.chunk", "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": null}]
        });
        if http::write_sse_data(stream, &chunk).is_err() {
            return false;
        }
    }
    true
}

// Logprobs de streaming de um token no formato de chat.
fn stream_token_logprobs(state: &ServerState, sampled: &SampledToken) -> serde_json::Value {
    json!({"content": chat_logprobs(state, std::slice::from_ref(sampled))})
}

/// Envia a resposta em SSE, respeitando sequências de parada.
#[allow(clippy::too_many_arguments)]
fn stream_chat(
    state: &ServerState,
    session: &mut lobster_llm_runtime::Session,
    prompt_ids: &[u32],
    prefilled: bool,
    config: &GenerationConfig,
    stops: &mut StopSequences,
    id: &str,
    model: &str,
    created: u64,
    max_tokens: usize,
    prompt_tokens: usize,
    thinking_open: bool,
    logprobs: bool,
    top_logprobs: usize,
    mut timer: GenerationTimer,
    stream: &mut TcpStream,
) -> Result<(), ApiError> {
    use crate::chat_output::ThinkStream;

    http::start_sse(stream)?;
    let first = json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
    });
    if http::write_sse_data(stream, &first).is_err() {
        return Ok(());
    }
    let mut parser = ThinkStream::new(thinking_open);
    let mut tool_index = 0usize;
    let mut saw_tool = false;
    let mut generated = Vec::new();
    let mut last_text = String::new();
    let mut stopped = false;
    let mut write_failed = false;
    let mut process = |token: u32, sampled: Option<&SampledToken>| -> bool {
        timer.on_token();
        generated.push(token);
        last_text = decode_generated(state, &generated);
        let (delta, hit) = stops.process(&last_text);
        let token_logprobs = sampled.map(|s| stream_token_logprobs(state, s));
        if !delta.is_empty()
            && !write_pieces(
                stream,
                parser.push(&delta),
                id,
                model,
                created,
                &mut tool_index,
                &mut saw_tool,
                token_logprobs.as_ref(),
            )
        {
            write_failed = true;
            return false;
        }
        if hit {
            stopped = true;
            return false;
        }
        true
    };
    let result = if logprobs {
        crate::chat_vision::run_generate_with_logprobs(
            state,
            session,
            prompt_ids,
            prefilled,
            config,
            top_logprobs,
            |sampled| process(sampled.token, Some(sampled)),
        )
    } else {
        crate::chat_vision::run_generate(state, session, prompt_ids, prefilled, config, |token| {
            process(token, None)
        })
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
        let mut pieces = parser.push(&tail);
        pieces.extend(parser.finish());
        if !write_pieces(
            stream,
            pieces,
            id,
            model,
            created,
            &mut tool_index,
            &mut saw_tool,
            None,
        ) {
            return Ok(());
        }
    } else if !write_pieces(
        stream,
        parser.finish(),
        id,
        model,
        created,
        &mut tool_index,
        &mut saw_tool,
        None,
    ) {
        return Ok(());
    }
    let finish = if stopped {
        "stop"
    } else if saw_tool {
        "tool_calls"
    } else {
        params::finish_reason(generated.len(), max_tokens)
    };
    let timings = timer.finish(prompt_tokens, generated.len());
    let last = json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
        "timings": crate::timings::timings_json(&timings)
    });
    let _ = http::write_sse_data(stream, &last);
    let _ = http::write_sse_done(stream);
    Ok(())
}
