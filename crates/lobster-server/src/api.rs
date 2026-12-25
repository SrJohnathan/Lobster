//! Despacho da API compatível com OpenAI (`/v1/chat/completions`, `/v1/completions`).

use std::io;
use std::net::TcpStream;

use serde_json::{Value, json};

use crate::chat;
use crate::completions;
use crate::http;
use crate::params::ApiError;
use crate::server::ServerState;

/// Trata `POST /v1/chat/completions`.
pub(crate) fn handle_chat_completions(
    state: &ServerState,
    body: &[u8],
    stream: &mut TcpStream,
) -> io::Result<()> {
    match chat::handle(state, body, stream) {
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
    match completions::handle(state, body, stream) {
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
pub(crate) fn parse_body(body: &[u8]) -> Result<Value, ApiError> {
    serde_json::from_slice(body)
        .map_err(|err| ApiError::BadRequest(format!("JSON inválido: {err}")))
}

/// Nome do modelo: o do pedido ou o nome padrão do servidor.
pub(crate) fn model_name(value: &Value, state: &ServerState) -> String {
    value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&state.model_name)
        .to_owned()
}
