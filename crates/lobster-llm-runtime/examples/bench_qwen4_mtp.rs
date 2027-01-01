//! Mede tokens/s de geração greedy do Qwen4 com e sem o caminho MTP.
//!
//! Uso: `bench_qwen4_mtp <shard1.gguf> [--threads N] [--max N] [--rounds N]
//! [--mode off|on|both] [--backend cpu|vulkan] [--mtp-file ARQ]
//! [--prompt TEXTO]`. O tempo de
//! decode é medido entre o primeiro e o último token emitido (exclui carga
//! e prefill). Com `--backend vulkan` o Qwen4 roda o caminho híbrido.

use std::path::PathBuf;
use std::time::Instant;

use lobster_llm_gguf::GgufSet;
use lobster_llm_runtime::{BackendKind, GenerationConfig, Runtime};
use lobster_llm_tokenizer::Tokenizer;

const DEFAULT_PROMPT: &str = "Explain in one short sentence why the sky is blue.";

// Configuração de uma execução de geração.
struct Options {
    path: PathBuf,
    threads: usize,
    max_tokens: usize,
    rounds: usize,
    modes: Vec<bool>,
    backend: BackendKind,
    mtp_file: Option<PathBuf>,
    prompt: String,
}

// Interpreta os argumentos da linha de comando.
fn parse_args() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().ok_or("informe o arquivo GGUF")?);
    let mut options = Options {
        path,
        threads: 4,
        max_tokens: 48,
        rounds: 2,
        modes: vec![false, true],
        backend: BackendKind::Cpu,
        mtp_file: None,
        prompt: DEFAULT_PROMPT.to_owned(),
    };
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} exige valor"))?;
        match flag.as_str() {
            "--threads" => options.threads = value.parse().map_err(|_| "threads inválido")?,
            "--max" => options.max_tokens = value.parse().map_err(|_| "max inválido")?,
            "--rounds" => options.rounds = value.parse().map_err(|_| "rounds inválido")?,
            "--mtp-file" => options.mtp_file = Some(PathBuf::from(value)),
            "--backend" => {
                options.backend = match value.as_str() {
                    "cpu" => BackendKind::Cpu,
                    "vulkan" => BackendKind::Vulkan,
                    _ => return Err("backend deve ser cpu ou vulkan".to_owned()),
                };
            }
            "--prompt" => options.prompt = value,
            "--mode" => {
                options.modes = match value.as_str() {
                    "off" => vec![false],
                    "on" => vec![true],
                    "both" => vec![false, true],
                    _ => return Err("modo deve ser off, on ou both".to_owned()),
                };
            }
            other => return Err(format!("opção desconhecida: {other}")),
        }
    }
    Ok(options)
}

// Gera greedy e devolve (tokens emitidos, ms entre primeiro e último token).
fn run_once(
    runtime: &Runtime,
    prompt: &[u32],
    max_tokens: usize,
    context: usize,
    mtp: bool,
) -> Result<(usize, f64), String> {
    // SAFETY: processo de benchmark isolado; a variável só controla o caminho
    // especulativo lido pelo runtime a cada geração.
    unsafe {
        std::env::set_var("LOBSTER_QWEN4_MTP", if mtp { "1" } else { "0" });
    }
    let mut session = runtime
        .new_session(context)
        .map_err(|err| err.to_string())?;
    let config = GenerationConfig::greedy(max_tokens, None);
    let mut emitted = 0usize;
    let mut first: Option<Instant> = None;
    let mut last: Option<Instant> = None;
    runtime
        .generate(&mut session, prompt, &config, |_token| {
            let now = Instant::now();
            first.get_or_insert(now);
            last = Some(now);
            emitted += 1;
            emitted < max_tokens
        })
        .map_err(|err| err.to_string())?;
    let elapsed_ms = match (first, last) {
        (Some(start), Some(end)) => end.duration_since(start).as_secs_f64() * 1e3,
        _ => 0.0,
    };
    Ok((emitted, elapsed_ms))
}

fn main() {
    let options = parse_args().unwrap_or_else(|err| {
        eprintln!("erro: {err}");
        std::process::exit(2);
    });
    let set = GgufSet::open(&options.path).expect("abrir GGUF");
    let tokenizer = Tokenizer::from_gguf(set.primary()).expect("tokenizer");
    let prompt = tokenizer
        .encode(&options.prompt, true)
        .expect("tokenizar prompt");
    let mtp_set = options
        .mtp_file
        .as_ref()
        .map(|path| GgufSet::open(path).expect("arquivo MTP separado"));
    let runtime = Runtime::from_gguf_set_with_backend_and_mtp(
        &set,
        options.backend,
        options.threads,
        mtp_set.as_ref(),
    )
    .expect("runtime");
    let context = prompt.len() + options.max_tokens + 8;
    println!(
        "prompt_tokens={} max_tokens={} threads={}",
        prompt.len(),
        options.max_tokens,
        options.threads
    );
    for round in 0..options.rounds {
        for &mtp in &options.modes {
            let (emitted, elapsed_ms) =
                run_once(&runtime, &prompt, options.max_tokens, context, mtp)
                    .unwrap_or_else(|err| panic!("falha na geração: {err}"));
            let rate = if elapsed_ms > 0.0 && emitted > 1 {
                (emitted - 1) as f64 * 1e3 / elapsed_ms
            } else {
                0.0
            };
            let label = if mtp { "mtp" } else { "off" };
            println!(
                "round={round} modo={label} tokens={emitted} decode_ms={elapsed_ms:.1} tok_s={rate:.2}"
            );
        }
    }
}
