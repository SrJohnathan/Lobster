//! Subcomando `chat`: conversa com o template do GGUF (interativa ou one-shot).

use std::io::Write;
use std::path::PathBuf;

use lobster_llm_gguf::GgufSet;
use lobster_llm_runtime::{
    BackendKind, ChatMessage, ChatRenderOptions, ChatTemplate, GenerationConfig, GenerationTimer,
    KvCacheDtype, ReasoningEffort, Runtime, SamplingParams, Session, StopSequences,
};
use lobster_llm_tokenizer::Tokenizer;

use crate::args;

/// Opções do subcomando `lobster chat`.
#[derive(Debug, Clone)]
pub struct ChatOptions {
    /// Caminho do arquivo GGUF.
    pub path: PathBuf,
    /// GGUF assistant separado para Gemma 4 ou Qwen4 (`--mtp-file`).
    pub mtp_file: Option<PathBuf>,
    /// Tokens candidatos por rodada MTP (1 por padrão; de 1 a 16).
    pub mtp_drafts: Option<usize>,
    /// Mensagem de sistema opcional.
    pub system: Option<String>,
    /// Mensagem única (one-shot); sem ela, o chat é interativo via stdin.
    pub message: Option<String>,
    /// Máximo de tokens novos por resposta.
    pub max_tokens: usize,
    /// Capacidade do KV cache.
    pub context: usize,
    /// Threads do backend CPU.
    pub threads: usize,
    /// Backend concreto (CPU por padrão).
    pub backend: BackendKind,
    /// Orçamento fixo do cache de pesos Vulkan em bytes (`None` = automático).
    pub vulkan_cache_bytes: Option<u64>,
    /// Lote lógico de prefill (`-b`); `None` = padrão do modelo.
    pub batch: Option<usize>,
    /// Micro-lote físico de prefill (`-ub`); `None` = padrão do modelo.
    pub ubatch: Option<usize>,
    /// Tipo de armazenamento das chaves do KV cache.
    pub cache_type_k: Option<KvCacheDtype>,
    /// Tipo de armazenamento dos valores do KV cache.
    pub cache_type_v: Option<KvCacheDtype>,
    /// Parâmetros de amostragem.
    pub sampling: SamplingParams,
    /// Sequências de parada opcionais.
    pub stop: Vec<String>,
    /// Esforço de raciocínio do template Qwen4.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Liga/desliga raciocínio do template Qwen4.
    pub enable_thinking: Option<bool>,
    /// Mantém raciocínio de turnos antigos no prompt.
    pub preserve_thinking: bool,
}

impl ChatOptions {
    fn defaults(path: PathBuf) -> Self {
        let threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        Self {
            path,
            mtp_file: None,
            mtp_drafts: None,
            system: None,
            message: None,
            max_tokens: 32,
            context: 512,
            threads,
            backend: BackendKind::Cpu,
            vulkan_cache_bytes: None,
            batch: None,
            ubatch: None,
            cache_type_k: None,
            cache_type_v: None,
            sampling: SamplingParams::default(),
            stop: Vec::new(),
            reasoning_effort: None,
            enable_thinking: None,
            preserve_thinking: true,
        }
    }

    fn validate(&self) -> Result<(), String> {
        if self.threads == 0 {
            return Err("--threads precisa ser maior que zero".to_owned());
        }
        if self.context == 0 {
            return Err("--context precisa ser maior que zero".to_owned());
        }
        if self.message.as_deref() == Some("") {
            return Err("--message não pode ser vazio".to_owned());
        }
        args::validate_batch_sizes(self.batch, self.ubatch)?;
        if let Some(drafts) = self.mtp_drafts {
            args::validate_mtp_drafts(drafts)?;
        }
        self.sampling.validate().map_err(|err| err.to_string())?;
        StopSequences::new(self.stop.clone()).map_err(|err| err.to_string())?;
        Ok(())
    }
}

/// Interpreta os argumentos do subcomando `chat`.
///
/// # Errors
///
/// Retorna mensagem de uso ou validação para argumentos inválidos.
pub fn parse(args: &[String]) -> Result<ChatOptions, String> {
    let Some(first) = args.first() else {
        return Err("uso: lobster chat <arquivo.gguf> [--system TEXTO] [--message TEXTO] [--max N] [--context N] [--threads N] [--backend cpu|vulkan|wgpu] [--vulkan-cache-mb N] [--mtp-file ARQ] [--mtp-draft N] [--temp F] [--top-k N] [--top-p F] [--min-p F] [--repeat-penalty F] [--repeat-last-n N] [--seed N]".to_owned());
    };
    if first.starts_with('-') {
        return Err("informe o arquivo GGUF antes das opções".to_owned());
    }
    let mut options = ChatOptions::defaults(PathBuf::from(first));
    let mut index = 1;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = args.get(index + 1);
        if args::apply_sampling(flag, value, &mut options.sampling)? {
            index += 2;
            continue;
        }
        match flag {
            "--system" | "-s" => {
                options.system = Some(
                    value
                        .cloned()
                        .ok_or_else(|| format!("{flag} exige um texto"))?,
                );
            }
            "--message" | "-m" => {
                options.message = Some(
                    value
                        .cloned()
                        .ok_or_else(|| format!("{flag} exige um texto"))?,
                );
            }
            "--mtp-file" => options.mtp_file = Some(args::parse_path(flag, value)?),
            "--mtp-draft" => options.mtp_drafts = Some(args::parse_usize(flag, value)?),
            "--max" | "-n" => options.max_tokens = args::parse_usize(flag, value)?,
            "--context" => options.context = args::parse_usize(flag, value)?,
            "--threads" | "-t" => options.threads = args::parse_usize(flag, value)?,
            "--backend" => options.backend = args::parse_backend(flag, value)?,
            "--vulkan-cache-mb" => {
                options.vulkan_cache_bytes = args::parse_vulkan_cache_mb(flag, value)?
            }
            "--batch" => options.batch = Some(args::parse_usize(flag, value)?),
            "--ubatch" => options.ubatch = Some(args::parse_usize(flag, value)?),
            "--cache-type-k" => options.cache_type_k = Some(args::parse_kv_dtype(flag, value)?),
            "--cache-type-v" => options.cache_type_v = Some(args::parse_kv_dtype(flag, value)?),
            "--stop" => options.stop.push(
                value
                    .cloned()
                    .ok_or_else(|| "--stop exige um texto".to_owned())?,
            ),
            "--reasoning-effort" => {
                let text = value
                    .cloned()
                    .ok_or_else(|| "--reasoning-effort exige xhigh, high, low ou off".to_owned())?;
                options.reasoning_effort = Some(match text.as_str() {
                    "xhigh" => ReasoningEffort::XHigh,
                    "high" => ReasoningEffort::High,
                    "low" => ReasoningEffort::Low,
                    "off" => ReasoningEffort::Off,
                    other => {
                        return Err(format!("--reasoning-effort inválido: {other}"));
                    }
                });
            }
            "--enable-thinking" => {
                let text = value
                    .cloned()
                    .ok_or_else(|| "--enable-thinking exige true ou false".to_owned())?;
                options.enable_thinking = Some(
                    text.parse::<bool>()
                        .map_err(|_| "--enable-thinking exige true ou false".to_owned())?,
                );
            }
            "--preserve-thinking" => {
                let text = value
                    .cloned()
                    .ok_or_else(|| "--preserve-thinking exige true ou false".to_owned())?;
                options.preserve_thinking = text
                    .parse::<bool>()
                    .map_err(|_| "--preserve-thinking exige true ou false".to_owned())?;
            }
            other => return Err(format!("opção desconhecida em chat: {other}")),
        }
        index += 2;
    }
    options.validate()?;
    Ok(options)
}

/// Processa uma mensagem do usuário, imprime a resposta e atualiza o histórico.
fn run_turn(
    runtime: &Runtime,
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    session: &mut Session,
    history: &mut Vec<ChatMessage>,
    user_message: &str,
    options: &ChatOptions,
) -> Result<(), String> {
    history.push(ChatMessage::user(user_message));
    let render_options = ChatRenderOptions {
        reasoning_effort: options.reasoning_effort,
        enable_thinking: options.enable_thinking,
        preserve_thinking: options.preserve_thinking,
        tools: Vec::new(),
    };
    let rendered = template
        .render_with_options(history, true, &render_options)
        .map_err(|err| err.to_string())?;
    let prompt_ids = match tokenizer.encode_with_special(&rendered, true) {
        Ok(ids) => ids,
        Err(err) => {
            history.pop();
            return Err(err.to_string());
        }
    };
    if prompt_ids.is_empty() {
        history.pop();
        return Err("o prompt não produziu tokens".to_owned());
    }
    let needed = prompt_ids
        .len()
        .checked_add(options.max_tokens)
        .ok_or_else(|| "prompt + max excede o limite representável".to_owned())?;
    if needed > options.context {
        history.pop();
        return Err(format!(
            "contexto insuficiente: prompt tem {} tokens e max={} (use --context pelo menos {needed})",
            prompt_ids.len(),
            options.max_tokens
        ));
    }
    session.reset();
    let config = GenerationConfig {
        max_new_tokens: options.max_tokens,
        sampling: options.sampling.clone(),
        eos_tokens: tokenizer.eog_token_ids(),
    };
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut generated = Vec::new();
    let mut last_text = String::new();
    let mut assistant_text = String::new();
    let mut stops = StopSequences::new(options.stop.clone()).map_err(|err| err.to_string())?;
    let mut timer = GenerationTimer::start();
    let result = runtime.generate(session, &prompt_ids, &config, |token| {
        timer.on_token();
        generated.push(token);
        last_text = tokenizer.decode(&generated).unwrap_or_default();
        let (delta, hit) = stops.process(&last_text);
        if !delta.is_empty() {
            assistant_text.push_str(&delta);
            let _ = out.write_all(delta.as_bytes());
            let _ = out.flush();
        }
        !hit
    });
    if result.is_ok() {
        let tail = stops.flush(&last_text);
        if !tail.is_empty() {
            assistant_text.push_str(&tail);
            let _ = out.write_all(tail.as_bytes());
            let _ = out.flush();
        }
    }
    let _ = writeln!(out);
    if result.is_ok() {
        let timings = timer.finish(prompt_ids.len(), generated.len());
        eprintln!("{}", crate::metrics::line(&timings));
    }
    match result {
        Ok(_) => {
            if !assistant_text.is_empty() {
                history.push(ChatMessage::assistant(assistant_text));
            }
            Ok(())
        }
        Err(err) => {
            history.pop();
            Err(err.to_string())
        }
    }
}

/// Executa o chat (one-shot com `--message` ou interativo via stdin).
///
/// # Errors
///
/// Retorna mensagem legível para erros de carregamento, template, tokenização,
/// contexto ou execução.
pub fn run(options: &ChatOptions) -> Result<(), String> {
    options.validate()?;
    let set = GgufSet::open(&options.path).map_err(|err| err.to_string())?;
    let tokenizer = Tokenizer::from_gguf(set.primary()).map_err(|err| err.to_string())?;
    let mut runtime = args::open_runtime(
        &set,
        options.mtp_file.as_deref(),
        options.backend,
        options.threads,
        options.vulkan_cache_bytes,
    )?;
    args::apply_batch_and_kv(
        &mut runtime,
        options.batch,
        options.ubatch,
        options.cache_type_k,
        options.cache_type_v,
        options.mtp_drafts,
    )?;
    let eos_text = tokenizer
        .eos_token_id()
        .and_then(|id| tokenizer.token_text(id))
        .unwrap_or("")
        .to_owned();
    let template =
        ChatTemplate::from_gguf(set.primary(), &eos_text).map_err(|err| err.to_string())?;
    let mut history = Vec::new();
    if let Some(system) = &options.system {
        history.push(ChatMessage::system(system.clone()));
    }
    let mut session = runtime
        .new_session(options.context)
        .map_err(|err| err.to_string())?;

    if let Some(message) = &options.message {
        return run_turn(
            &runtime,
            &tokenizer,
            &template,
            &mut session,
            &mut history,
            message,
            options,
        );
    }

    let input = std::io::stdin();
    let stdout = std::io::stdout();
    loop {
        {
            let mut out = stdout.lock();
            write!(out, "> ").map_err(|err| err.to_string())?;
            out.flush().map_err(|err| err.to_string())?;
        }
        let mut line = String::new();
        if input.read_line(&mut line).map_err(|err| err.to_string())? == 0 {
            break;
        }
        let message = line.trim();
        if message.is_empty() {
            continue;
        }
        match message {
            "/exit" | "/quit" => break,
            "/reset" => {
                history.clear();
                if let Some(system) = &options.system {
                    history.push(ChatMessage::system(system.clone()));
                }
                println!("(histórico limpo)");
                continue;
            }
            _ => {}
        }
        if let Err(err) = run_turn(
            &runtime,
            &tokenizer,
            &template,
            &mut session,
            &mut history,
            message,
            options,
        ) {
            eprintln!("erro: {err}");
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod tests;
