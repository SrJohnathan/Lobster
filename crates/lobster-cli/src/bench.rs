//! Subcomando `bench`: mede carga, prefill e decode de um modelo GGUF.

use std::path::PathBuf;
use std::time::Instant;

use lobster_llm_gguf::GgufSet;
use lobster_llm_runtime::{BackendKind, KvCacheDtype};

use crate::args;

/// Opções do subcomando `lobster bench`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchOptions {
    /// Caminho do arquivo GGUF.
    pub path: PathBuf,
    /// GGUF assistant separado para Gemma 4 ou Qwen4 (`--mtp-file`).
    pub mtp_file: Option<PathBuf>,
    /// Tokens candidatos por rodada MTP (1 por padrão; de 1 a 16).
    pub mtp_drafts: Option<usize>,
    /// Quantidade de tokens processados no prefill.
    pub prompt_tokens: usize,
    /// Quantidade de passos de decode medidos.
    pub gen_tokens: usize,
    /// Capacidade do KV cache (precisa caber prompt e tokens gerados).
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
}

impl BenchOptions {
    /// Valores padrão para um arquivo.
    fn defaults(path: PathBuf) -> Self {
        let threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        Self {
            path,
            mtp_file: None,
            mtp_drafts: None,
            prompt_tokens: 32,
            gen_tokens: 16,
            context: 256,
            threads,
            backend: BackendKind::Cpu,
            vulkan_cache_bytes: None,
            batch: None,
            ubatch: None,
            cache_type_k: None,
            cache_type_v: None,
        }
    }

    /// Valida os limites numéricos das opções.
    fn validate(&self) -> Result<(), String> {
        if self.prompt_tokens == 0 {
            return Err("--prompt precisa ser maior que zero".to_owned());
        }
        if self.threads == 0 {
            return Err("--threads precisa ser maior que zero".to_owned());
        }
        let needed = self
            .prompt_tokens
            .checked_add(self.gen_tokens)
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| "prompt + gen excede o limite representável".to_owned())?;
        if self.context < needed {
            return Err(format!(
                "--context ({}) precisa ser pelo menos prompt + gen + 1 ({needed})",
                self.context
            ));
        }
        args::validate_batch_sizes(self.batch, self.ubatch)?;
        if let Some(drafts) = self.mtp_drafts {
            args::validate_mtp_drafts(drafts)?;
        }
        Ok(())
    }
}

/// Lê um valor inteiro positivo da opção atual.
fn parse_usize(flag: &str, value: Option<&String>) -> Result<usize, String> {
    let value = value.ok_or_else(|| format!("{flag} exige um valor inteiro"))?;
    value
        .parse::<usize>()
        .map_err(|_| format!("valor inválido para {flag}: {value}"))
}

/// Interpreta os argumentos do subcomando `bench`.
///
/// # Errors
///
/// Retorna mensagem de uso ou validação para argumentos inválidos.
pub fn parse(args: &[String]) -> Result<BenchOptions, String> {
    let Some(first) = args.first() else {
        return Err(
            "uso: lobster bench <arquivo.gguf> [--prompt N] [--gen N] [--context N] [--threads N] [--backend cpu|vulkan|wgpu] [--vulkan-cache-mb N] [--mtp-file ARQ] [--mtp-draft N]"
                .to_owned(),
        );
    };
    if first.starts_with('-') {
        return Err("informe o arquivo GGUF antes das opções".to_owned());
    }
    let mut options = BenchOptions::defaults(PathBuf::from(first));
    let mut index = 1;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = args.get(index + 1);
        match flag {
            "--mtp-file" => options.mtp_file = Some(args::parse_path(flag, value)?),
            "--mtp-draft" => options.mtp_drafts = Some(parse_usize(flag, value)?),
            "--prompt" => options.prompt_tokens = parse_usize(flag, value)?,
            "--gen" => options.gen_tokens = parse_usize(flag, value)?,
            "--context" => options.context = parse_usize(flag, value)?,
            "--threads" => options.threads = parse_usize(flag, value)?,
            "--backend" => options.backend = args::parse_backend(flag, value)?,
            "--vulkan-cache-mb" => {
                options.vulkan_cache_bytes = args::parse_vulkan_cache_mb(flag, value)?
            }
            "--batch" => options.batch = Some(parse_usize(flag, value)?),
            "--ubatch" => options.ubatch = Some(parse_usize(flag, value)?),
            "--cache-type-k" => options.cache_type_k = Some(args::parse_kv_dtype(flag, value)?),
            "--cache-type-v" => options.cache_type_v = Some(args::parse_kv_dtype(flag, value)?),
            other => return Err(format!("opção desconhecida em bench: {other}")),
        }
        index += 2;
    }
    options.validate()?;
    Ok(options)
}

/// Escolhe o maior logit finito, mantendo o menor índice em empates.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (index, &value) in logits.iter().enumerate() {
        if value.is_finite() && value > best.1 {
            best = (index, value);
        }
    }
    best.0 as u32
}

/// Taxa em itens por segundo, tratando contagem ou tempo nulos.
fn rate(count: usize, seconds: f64) -> f64 {
    if count == 0 || seconds <= 0.0 {
        0.0
    } else {
        count as f64 / seconds
    }
}

/// Executa o benchmark e imprime as métricas na saída padrão.
///
/// # Errors
///
/// Retorna mensagem legível para erros de carregamento, alocação ou execução.
pub fn run(options: &BenchOptions) -> Result<(), String> {
    options.validate()?;
    let load_start = Instant::now();
    let set = GgufSet::open(&options.path).map_err(|err| err.to_string())?;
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
    let load_s = load_start.elapsed().as_secs_f64();

    let n_vocab = runtime.config().n_vocab;
    let prompt_ids: Vec<u32> = (0..options.prompt_tokens)
        .map(|index| ((index * 7 + 1) % n_vocab) as u32)
        .collect();
    let mut session = runtime
        .new_session(options.context)
        .map_err(|err| err.to_string())?;

    let prefill_start = Instant::now();
    runtime
        .forward(&mut session, &prompt_ids)
        .map_err(|err| err.to_string())?;
    let prefill_s = prefill_start.elapsed().as_secs_f64();

    let mut next = argmax(session.logits_values());
    let mut generated = Vec::with_capacity(options.gen_tokens);
    let decode_start = Instant::now();
    for _ in 0..options.gen_tokens {
        generated.push(next);
        runtime
            .forward(&mut session, &[next])
            .map_err(|err| err.to_string())?;
        next = argmax(session.logits_values());
    }
    let decode_s = decode_start.elapsed().as_secs_f64();

    println!("arquivo: {}", options.path.display());
    println!("backend: {}", runtime.backend_kind());
    println!("threads: {}", options.threads);
    println!("contexto: {}", options.context);
    println!("prompt_tokens: {}", options.prompt_tokens);
    println!("gen_tokens: {}", options.gen_tokens);
    println!("carga_s: {load_s:.4}");
    println!("prefill_s: {prefill_s:.4}");
    println!(
        "prefill_tok_s: {:.2}",
        rate(options.prompt_tokens, prefill_s)
    );
    println!("decode_s: {decode_s:.4}");
    println!("decode_tok_s: {:.2}", rate(options.gen_tokens, decode_s));
    println!(
        "ultimo_token: {}",
        generated.last().copied().unwrap_or(next)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn padroes_e_opcoes() {
        let options = parse(&args(&["modelo.gguf"])).expect("padrões");
        assert_eq!(options.path, PathBuf::from("modelo.gguf"));
        assert_eq!(options.prompt_tokens, 32);
        assert_eq!(options.gen_tokens, 16);
        assert_eq!(options.context, 256);
        assert!(options.threads >= 1);
        assert_eq!(options.backend, BackendKind::Cpu);

        let options = parse(&args(&[
            "m.gguf",
            "--prompt",
            "4",
            "--gen",
            "0",
            "--context",
            "8",
            "--threads",
            "3",
            "--backend",
            "vulkan",
        ]))
        .expect("opções válidas");
        assert_eq!(options.prompt_tokens, 4);
        assert_eq!(options.gen_tokens, 0);
        assert_eq!(options.context, 8);
        assert_eq!(options.threads, 3);
        assert_eq!(options.backend, BackendKind::Vulkan);
        assert_eq!(options.vulkan_cache_bytes, None);

        let options =
            parse(&args(&["m.gguf", "--vulkan-cache-mb", "512"])).expect("orçamento Vulkan");
        assert_eq!(options.vulkan_cache_bytes, Some(512 << 20));

        let options = parse(&args(&[
            "m.gguf",
            "--mtp-file",
            "mtp.gguf",
            "--mtp-draft",
            "4",
        ]))
        .expect("arquivo MTP separado");
        assert_eq!(options.mtp_file, Some(PathBuf::from("mtp.gguf")));
        assert_eq!(options.mtp_drafts, Some(4));
    }

    #[test]
    fn argumentos_invalidos() {
        assert!(parse(&args(&[])).is_err());
        assert!(parse(&args(&["--prompt", "1"])).is_err());
        assert!(parse(&args(&["m.gguf", "--desconhecida", "1"])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", "x"])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", "0"])).is_err());
        assert!(parse(&args(&["m.gguf", "--threads", "0"])).is_err());
        assert!(parse(&args(&["m.gguf", "--context", "4"])).is_err());
        assert!(parse(&args(&["m.gguf", "--backend", "metal"])).is_err());
        assert!(parse(&args(&["m.gguf", "--vulkan-cache-mb", "0"])).is_err());
        assert!(parse(&args(&["m.gguf", "--vulkan-cache-mb", "x"])).is_err());
        assert!(parse(&args(&["m.gguf", "--mtp-file"])).is_err());
        assert!(parse(&args(&["m.gguf", "--mtp-draft", "0"])).is_err());
    }
}
