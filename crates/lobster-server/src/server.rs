//! Servidor HTTP mínimo com API compatível com OpenAI.

use std::fmt;
use std::io::{self, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;

use lobster_llm_gguf::{GgufError, GgufSet};
use lobster_llm_runtime::{
    BackendKind, ChatTemplate, KvCacheDtype, Runtime, RuntimeError, VisionBackend, VisionProjector,
};
use lobster_llm_tokenizer::{Tokenizer, TokenizerError};
use serde_json::json;

use crate::api;
use crate::http;
use crate::params;
use crate::prefix::PrefixCache;

/// Configuração do servidor HTTP.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Caminho do arquivo GGUF.
    pub path: PathBuf,
    /// Endereço de escuta (padrão `127.0.0.1`).
    pub host: String,
    /// Porta TCP (`0` escolhe uma porta livre; padrão `8080`).
    pub port: u16,
    /// Threads do backend CPU.
    pub threads: usize,
    /// Backend concreto (CPU por padrão).
    pub backend: BackendKind,
    /// Capacidade do KV cache por requisição.
    pub context: usize,
    /// Nome do modelo exposto na API (padrão: nome do arquivo).
    pub model_name: Option<String>,
    /// Chave exigida em `Authorization: Bearer <chave>` nas rotas `/v1/*`.
    pub api_key: Option<String>,
    /// Limite de requisições de geração simultâneas (`0` = sem limite).
    pub max_concurrency: usize,
    /// Lote lógico de prefill (`-b`); `None` = padrão do modelo.
    pub batch: Option<usize>,
    /// Micro-lote físico de prefill (`-ub`); `None` = padrão do modelo.
    pub ubatch: Option<usize>,
    /// Tipo de armazenamento das chaves do KV cache.
    pub cache_type_k: Option<KvCacheDtype>,
    /// Tipo de armazenamento dos valores do KV cache.
    pub cache_type_v: Option<KvCacheDtype>,
    /// Caminho do mmproj; quando presente habilita imagens no chat.
    pub mmproj: Option<PathBuf>,
    /// GGUF separado só com o bloco MTP do Qwen4 (`--mtp-file`).
    pub mtp_file: Option<PathBuf>,
    /// Backend do encoder visual (`None` = segue o backend do runtime).
    pub vision_backend: Option<VisionBackend>,
}

impl ServerConfig {
    /// Configuração padrão para um arquivo GGUF.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let threads = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        Self {
            path: path.into(),
            host: "127.0.0.1".to_owned(),
            port: 8080,
            threads,
            backend: BackendKind::Cpu,
            context: 1024,
            model_name: None,
            api_key: None,
            max_concurrency: 0,
            batch: None,
            ubatch: None,
            cache_type_k: None,
            cache_type_v: None,
            mmproj: None,
            mtp_file: None,
            vision_backend: None,
        }
    }
}

/// Erro do servidor.
#[derive(Debug)]
pub enum ServerError {
    /// Configuração inválida.
    Config(String),
    /// Erro ao abrir o GGUF.
    Gguf(GgufError),
    /// Erro do runtime ao carregar o modelo.
    Runtime(RuntimeError),
    /// Erro do tokenizer.
    Tokenizer(TokenizerError),
    /// Erro de E/S ou de bind.
    Io {
        /// Contexto da operação.
        context: &'static str,
        /// Erro original.
        source: io::Error,
    },
}

impl fmt::Display for ServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(message) => write!(f, "configuração inválida: {message}"),
            Self::Gguf(err) => write!(f, "erro GGUF: {err}"),
            Self::Runtime(err) => write!(f, "erro do runtime: {err}"),
            Self::Tokenizer(err) => write!(f, "erro do tokenizer: {err}"),
            Self::Io { context, source } => write!(f, "{context}: {source}"),
        }
    }
}

impl std::error::Error for ServerError {}

impl From<GgufError> for ServerError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<RuntimeError> for ServerError {
    fn from(err: RuntimeError) -> Self {
        Self::Runtime(err)
    }
}

impl From<TokenizerError> for ServerError {
    fn from(err: TokenizerError) -> Self {
        Self::Tokenizer(err)
    }
}

/// Estado compartilhado entre conexões (runtime e tokenizer são imutáveis).
pub(crate) struct ServerState {
    pub(crate) runtime: Runtime,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) vision: Option<VisionProjector>,
    pub(crate) template: ChatTemplate,
    pub(crate) model_name: String,
    pub(crate) context: usize,
    pub(crate) created: u64,
    pub(crate) next_id: AtomicU64,
    pub(crate) api_key: Option<String>,
    pub(crate) max_concurrency: usize,
    pub(crate) active_requests: AtomicUsize,
    /// Prefixo do último prompt de chat para reuso entre turnos.
    pub(crate) prefix: PrefixCache,
}

// Decrementa o contador de requisições ativas ao sair do escopo.
struct ConcurrencyGuard<'a> {
    counter: &'a AtomicUsize,
}

impl Drop for ConcurrencyGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Inicia o servidor HTTP e bloqueia até um erro fatal no listener.
///
/// # Errors
///
/// Retorna erro de configuração, carregamento do modelo, tokenizer/template ou
/// de bind/listener.
pub fn serve(config: ServerConfig) -> Result<(), ServerError> {
    if config.threads == 0 {
        return Err(ServerError::Config(
            "threads precisa ser maior que zero".to_owned(),
        ));
    }
    if config.context == 0 {
        return Err(ServerError::Config(
            "context precisa ser maior que zero".to_owned(),
        ));
    }
    let set = GgufSet::open(&config.path)?;
    let tokenizer = Tokenizer::from_gguf(set.primary())?;
    let mtp_set = config.mtp_file.as_ref().map(GgufSet::open).transpose()?;
    let mut runtime = Runtime::from_gguf_set_with_backend_and_mtp(
        &set,
        config.backend,
        config.threads,
        mtp_set.as_ref(),
    )?;
    if config.batch.is_some() || config.ubatch.is_some() {
        runtime
            .set_batch_sizes(config.batch, config.ubatch)
            .map_err(ServerError::Runtime)?;
    }
    if config.cache_type_k.is_some() || config.cache_type_v.is_some() {
        runtime
            .set_kv_cache_dtypes(config.cache_type_k, config.cache_type_v)
            .map_err(ServerError::Runtime)?;
    }
    let vision = match &config.mmproj {
        Some(path) => Some(VisionProjector::open(path)?),
        None => None,
    };
    if let Some(choice) = config.vision_backend {
        runtime.set_vision_backend(choice);
    }
    let eos_text = tokenizer
        .eos_token_id()
        .and_then(|id| tokenizer.token_text(id))
        .unwrap_or("")
        .to_owned();
    let template = ChatTemplate::from_gguf(set.primary(), &eos_text)?;
    let model_name = config.model_name.clone().unwrap_or_else(|| {
        config
            .path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("modelo")
            .to_owned()
    });
    let state = Arc::new(ServerState {
        runtime,
        tokenizer,
        vision,
        template,
        model_name,
        context: config.context,
        created: params::now_secs(),
        next_id: AtomicU64::new(1),
        api_key: config.api_key.clone(),
        max_concurrency: config.max_concurrency,
        active_requests: AtomicUsize::new(0),
        prefix: PrefixCache::new(),
    });
    let address = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&address).map_err(|source| ServerError::Io {
        context: "não foi possível abrir o listener",
        source,
    })?;
    let local = listener
        .local_addr()
        .map(|addr| addr.to_string())
        .unwrap_or(address);
    eprintln!(
        "lobster-server ouvindo em http://{local} (modelo {})",
        state.model_name
    );
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let state = Arc::clone(&state);
                thread::spawn(move || {
                    if let Err(err) = handle_connection(stream, &state) {
                        eprintln!("conexão encerrada: {err}");
                    }
                });
            }
            Err(err) => eprintln!("falha ao aceitar conexão: {err}"),
        }
    }
    Ok(())
}

/// Lê uma requisição, despacha a rota e escreve a resposta.
fn handle_connection(mut stream: TcpStream, state: &Arc<ServerState>) -> io::Result<()> {
    let request = {
        let mut reader = BufReader::new(stream.try_clone()?);
        match http::read_request(&mut reader)? {
            Some(request) => request,
            None => return Ok(()),
        }
    };
    if request.method == "OPTIONS" {
        stream.write_all(
            b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: content-type, authorization\r\nAccess-Control-Allow-Methods: POST, GET, OPTIONS\r\nConnection: close\r\n\r\n",
        )?;
        return stream.flush();
    }
    if request.path.starts_with("/v1/")
        && let Some(key) = &state.api_key
    {
        let expected = format!("Bearer {key}");
        if request.authorization.as_deref() != Some(expected.as_str()) {
            return http::write_error(&mut stream, 401, "chave de API ausente ou inválida");
        }
    }
    let generation = matches!(
        (request.method.as_str(), request.path.as_str()),
        ("POST", "/v1/chat/completions" | "/v1/completions")
    );
    let _guard = if generation && state.max_concurrency > 0 {
        let previous = state.active_requests.fetch_add(1, Ordering::AcqRel);
        if previous >= state.max_concurrency {
            state.active_requests.fetch_sub(1, Ordering::AcqRel);
            return http::write_error(
                &mut stream,
                429,
                "limite de requisições simultâneas atingido",
            );
        }
        Some(ConcurrencyGuard {
            counter: &state.active_requests,
        })
    } else {
        None
    };
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => http::write_json(&mut stream, 200, &json!({"status": "ok"})),
        ("GET", "/v1/models") => http::write_json(&mut stream, 200, &api::models_response(state)),
        ("POST", "/v1/chat/completions") => {
            api::handle_chat_completions(state, &request.body, &mut stream)
        }
        ("POST", "/v1/completions") => api::handle_completions(state, &request.body, &mut stream),
        (_, "/health" | "/v1/models" | "/v1/chat/completions" | "/v1/completions") => {
            http::write_error(&mut stream, 405, "método não permitido")
        }
        _ => http::write_error(&mut stream, 404, "rota não encontrada"),
    }
}
