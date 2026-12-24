//! Interface de linha de comando do Lobster.
//!
//! Nesta fase o binário apenas responde a `--help` e `--version`. A inspeção
//! de modelos GGUF será adicionada na Fase 1 do plano, consumindo o runtime
//! quando ele existir.

use std::process::ExitCode;

/// Texto de ajuda exibido para `--help` e em invocações sem argumentos.
const HELP: &str = "\
lobster — motor de inferência GGUF em Rust puro

Uso:
  lobster [OPÇÕES]

Opções:
  -h, --help       Exibe esta ajuda
  -V, --version    Exibe a versão

Comandos de inspeção de modelos e geração de texto ainda não foram implementados.";

/// Resultado do processamento dos argumentos da linha de comando.
enum Command {
    Help,
    Version,
    Unknown(String),
}

/// Interpreta os argumentos recebidos (sem o nome do executável).
fn parse_args(args: &[String]) -> Command {
    let Some(first) = args.first() else {
        return Command::Help;
    };

    match first.as_str() {
        "-h" | "--help" => Command::Help,
        "-V" | "--version" => Command::Version,
        other => Command::Unknown(other.to_owned()),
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
        Command::Unknown(arg) => {
            eprintln!("argumento desconhecido: {arg}");
            eprintln!("use `lobster --help` para ver as opções disponíveis");
            ExitCode::from(2)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    run(&args)
}
