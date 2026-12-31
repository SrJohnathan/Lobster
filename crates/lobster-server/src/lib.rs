//! Servidor HTTP local com API compatível com OpenAI para o Lobster.
//!
//! Expõe `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` e
//! `POST /v1/completions` (JSON e SSE streaming), usando o template de conversa
//! e o tokenizer do próprio GGUF. Cada requisição cria uma sessão própria; o
//! runtime e o tokenizer são compartilhados entre conexões.

mod api;
mod base64;
mod chat;
mod chat_output;
mod chat_tools;
mod chat_vision;
mod completions;
mod http;
mod params;
mod prefix;
mod server;
mod timings;

pub use server::{ServerConfig, ServerError, serve};
