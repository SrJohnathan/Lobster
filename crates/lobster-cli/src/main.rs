//! Interface de linha de comando do Lobster.
//!
//! Implementa `--help`, `--version`, `inspect` (metadados e tensores de um
//! arquivo GGUF), `bench` (tempo de carga, prefill e decode), `generate`
//! (geração de texto com amostragem) e `chat` (conversa com template do GGUF).

mod args;
mod bench;
mod chat;
mod generate;
mod generate_vision;
mod inspect;
mod metrics;

use std::path::PathBuf;
use std::process::ExitCode;

/// Texto de ajuda exibido para `--help` e em invocações sem argumentos.
const HELP: &str = "\
lobster — motor de inferência GGUF em Rust puro

Uso:
  lobster [OPÇÕES]
  lobster inspect <arquivo.gguf>
  lobster bench <arquivo.gguf> [--prompt N] [--gen N] [--context N] [--threads N]
                 [--backend cpu|vulkan|wgpu] [--vulkan-cache-mb N]
                 [--batch N] [--ubatch N] [--cache-type-k T] [--cache-type-v T]
  lobster generate <arquivo.gguf> --prompt TEXTO [--max N] [--context N] [--threads N]
                   [--mmproj PROJETOR.gguf --image IMAGEM]
                   [--backend cpu|vulkan|wgpu] [--vulkan-cache-mb N]
                   [--batch N] [--ubatch N] [--cache-type-k T] [--cache-type-v T]
                   [--temp F] [--top-k N] [--top-p F] [--min-p F]
                   [--repeat-penalty F] [--frequency-penalty F] [--presence-penalty F]
                   [--repeat-last-n N] [--seed N] [--stop TEXTO]
  lobster chat <arquivo.gguf> [--system TEXTO] [--message TEXTO] [--max N] [--context N] [--threads N]
               [--backend cpu|vulkan|wgpu] [--vulkan-cache-mb N]
               [--batch N] [--ubatch N] [--cache-type-k T] [--cache-type-v T]
               [--temp F] [--top-k N] [--top-p F] [--min-p F]
               [--repeat-penalty F] [--frequency-penalty F] [--presence-penalty F]
               [--repeat-last-n N] [--seed N] [--stop TEXTO]

Opções:
  -h, --help       Exibe esta ajuda
  -V, --version    Exibe a versão
  --backend B      Backend de execução: cpu (padrão), vulkan ou wgpu
  --threads N      Threads do backend CPU (ignorado por vulkan/wgpu)
  --vulkan-cache-mb N  Orçamento do cache de pesos Vulkan em MiB (padrão: automático)
  --batch N        Lote lógico de prefill (-b); padrão do modelo
  --ubatch N       Micro-lote físico de prefill (-ub); padrão do modelo
  --mtp-file ARQ   GGUF assistant separado (Gemma 4 ou Qwen4; generate/chat/bench)
  --mtp-draft N    Tokens candidatos MTP por rodada (1 por padrão; de 1 a 16)
  --cache-type-k T Tipo do KV de chaves: f32 (padrão), q8_0 ou q4_0
  --cache-type-v T Tipo do KV de valores: f32 (padrão), q8_0 ou q4_0

Comandos:
  inspect          Exibe versão, alinhamento, metadados e tensores de um arquivo GGUF
  bench            Mede carga, prefill e decode (padrões: prompt 32, gen 16, contexto 256)
  generate         Gera texto a partir de um prompt (completion cru, streaming)
                   Para LLaVA e Gemma 4, use <image> no prompt com --mmproj e --image
  chat             Conversa com o template do GGUF (interativo ou one-shot com --message)";

/// Resultado do processamento dos argumentos da linha de comando.
enum Command {
    Help,
    Version,
    Inspect(PathBuf),
    Bench(bench::BenchOptions),
    Generate(generate::GenerateOptions),
    Chat(chat::ChatOptions),
    Invalid(String),
}

/// Interpreta os argumentos recebidos (sem o nome do executável).
fn parse_args(args: &[String]) -> Command {
    let Some(first) = args.first() else {
        return Command::Help;
    };

    match first.as_str() {
        "-h" | "--help" => Command::Help,
        "-V" | "--version" => Command::Version,
        "inspect" => match args.get(1) {
            Some(path) if args.len() == 2 => Command::Inspect(PathBuf::from(path)),
            Some(_) => Command::Invalid("uso: lobster inspect <arquivo.gguf>".to_owned()),
            None => {
                Command::Invalid("informe o arquivo: lobster inspect <arquivo.gguf>".to_owned())
            }
        },
        "bench" => match bench::parse(&args[1..]) {
            Ok(options) => Command::Bench(options),
            Err(message) => Command::Invalid(message),
        },
        "generate" => match generate::parse(&args[1..]) {
            Ok(options) => Command::Generate(options),
            Err(message) => Command::Invalid(message),
        },
        "chat" => match chat::parse(&args[1..]) {
            Ok(options) => Command::Chat(options),
            Err(message) => Command::Invalid(message),
        },
        other => Command::Invalid(format!("argumento desconhecido: {other}")),
    }
}

/// Executa o CLI e devolve o código de saída do processo.
fn run(args: &[String]) -> ExitCode {
    match parse_args(args) {
        Command::Help => {
            println!("{HELP}");
            ExitCode::SUCCESS
        }
        Command::Version => {
            println!("lobster {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Command::Inspect(path) => match inspect::print(&path) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("erro: {err}");
                ExitCode::FAILURE
            }
        },
        Command::Bench(options) => match bench::run(&options) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("erro: {message}");
                ExitCode::FAILURE
            }
        },
        Command::Generate(options) => match generate::run(&options) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("erro: {message}");
                ExitCode::FAILURE
            }
        },
        Command::Chat(options) => match chat::run(&options) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("erro: {message}");
                ExitCode::FAILURE
            }
        },
        Command::Invalid(message) => {
            eprintln!("{message}");
            eprintln!("use `lobster --help` para ver as opções disponíveis");
            ExitCode::from(2)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    run(&args)
}
