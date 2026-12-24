//! Interface de linha de comando do Lobster.
//!
//! Implementa `--help`, `--version` e o subcomando `inspect`, que lista
//! metadados e tensores de um arquivo GGUF. A geração de texto será adicionada
//! quando o runtime existir.

mod inspect;

use std::path::PathBuf;
use std::process::ExitCode;

/// Texto de ajuda exibido para `--help` e em invocações sem argumentos.
const HELP: &str = "\
lobster — motor de inferência GGUF em Rust puro

Uso:
  lobster [OPÇÕES]
  lobster inspect <arquivo.gguf>

Opções:
  -h, --help       Exibe esta ajuda
  -V, --version    Exibe a versão

Comandos:
  inspect          Exibe versão, alinhamento, metadados e tensores de um arquivo GGUF";

/// Resultado do processamento dos argumentos da linha de comando.
enum Command {
    Help,
    Version,
    Inspect(PathBuf),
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
