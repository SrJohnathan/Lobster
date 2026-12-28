//! Leitura de requisições HTTP/1.1 mínimas e escrita de respostas JSON/SSE.

use std::io::{self, BufRead, Write};
use std::net::TcpStream;

use serde_json::Value;

/// Tamanho máximo aceito para o corpo de uma requisição (4 MiB).
const MAX_BODY: usize = 4 * 1024 * 1024;

/// Requisição HTTP lida do cliente.
pub(crate) struct Request {
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) authorization: Option<String>,
    pub(crate) body: Vec<u8>,
}

/// Lê uma requisição HTTP/1.1 (método, caminho, cabeçalhos e corpo).
///
/// Retorna `Ok(None)` quando a conexão é fechada antes de qualquer byte.
pub(crate) fn read_request<R: BufRead>(reader: &mut R) -> io::Result<Option<Request>> {
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "linha de requisição vazia"))?
        .to_owned();
    let target = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "caminho ausente"))?;
    let path = target.split('?').next().unwrap_or(target).to_owned();

    let mut content_length = 0usize;
    let mut authorization = None;
    loop {
        line.clear();
        let read = reader.read_line(&mut line)?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse::<usize>().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "content-length inválido")
                })?;
            } else if name.trim().eq_ignore_ascii_case("authorization") {
                authorization = Some(value.trim().to_owned());
            }
        }
    }
    if content_length > MAX_BODY {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corpo da requisição excede o limite",
        ));
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok(Some(Request {
        method,
        path,
        authorization,
        body,
    }))
}

/// Frase de status HTTP para os códigos usados pelo servidor.
fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        429 => "Too Many Requests",
        _ => "Internal Server Error",
    }
}

/// Escreve uma resposta JSON completa com `Connection: close`.
pub(crate) fn write_json(stream: &mut TcpStream, status: u16, body: &Value) -> io::Result<()> {
    let payload = serde_json::to_vec(body)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
    write!(
        stream,
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: content-type, authorization\r\nAccess-Control-Allow-Methods: POST, GET, OPTIONS\r\n\r\n",
        reason(status),
        payload.len()
    )?;
    stream.write_all(&payload)?;
    stream.flush()
}

/// Escreve uma resposta de erro no formato OpenAI.
pub(crate) fn write_error(stream: &mut TcpStream, status: u16, message: &str) -> io::Result<()> {
    let error_type = match status {
        400 => "invalid_request_error",
        401 => "authentication_error",
        429 => "rate_limit_error",
        _ => "server_error",
    };
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": error_type,
            "code": status,
        }
    });
    write_json(stream, status, &body)
}

/// Envia os cabeçalhos de uma resposta SSE (`text/event-stream`).
pub(crate) fn start_sse(stream: &mut TcpStream) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: content-type, authorization\r\nAccess-Control-Allow-Methods: POST, GET, OPTIONS\r\n\r\n"
    )?;
    stream.flush()
}

/// Envia um evento SSE com um objeto JSON (`data: {...}\n\n`).
pub(crate) fn write_sse_data(stream: &mut TcpStream, value: &Value) -> io::Result<()> {
    let line = format!(
        "data: {}\n\n",
        serde_json::to_string(value)
            .map_err(|err| { io::Error::new(io::ErrorKind::InvalidData, err.to_string()) })?
    );
    stream.write_all(line.as_bytes())?;
    stream.flush()
}

/// Envia o terminador SSE `data: [DONE]\n\n`.
pub(crate) fn write_sse_done(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}

#[cfg(test)]
#[path = "http_tests.rs"]
mod tests;
