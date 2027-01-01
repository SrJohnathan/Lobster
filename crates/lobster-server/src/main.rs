//! Binário do servidor HTTP compatível com OpenAI.

use std::path::PathBuf;
use std::process::ExitCode;

use lobster_llm_runtime::{BackendKind, KvCacheDtype, VisionBackend};
use lobster_server::{ServerConfig, serve};

const HELP: &str = "\
lobster-server — servidor HTTP local com API compatível com OpenAI

Uso:
  lobster-server <arquivo.gguf> [--host H] [--port P] [--threads N]
                 [--backend cpu|vulkan|wgpu] [--context N] [--model NOME]
                 [--api-key CHAVE] [--max-concurrency N]
                 [--batch N] [--ubatch N] [--cache-type-k T] [--cache-type-v T]
                 [--mmproj ARQ.mmproj] [--mtp-file ARQ] [--vision-backend cpu|gpu]

Opções:
  -h, --help           Exibe esta ajuda
  -V, --version        Exibe a versão
  --host H             Endereço de escuta (padrão: 127.0.0.1)
  --port P             Porta TCP (padrão: 8080; 0 escolhe uma porta livre)
  --threads N          Threads do backend CPU (padrão: núcleos disponíveis)
  --backend B          Backend de execução: cpu (padrão), vulkan ou wgpu
  --context N          Capacidade do KV cache por requisição (padrão: 1024)
  --model NOME         Nome exposto em /v1/models (padrão: nome do arquivo)
  --api-key CHAVE      Exige Authorization: Bearer CHAVE em /v1/*
  --max-concurrency N  Limite de gerações simultâneas (0 = sem limite)
  --batch N            Lote lógico de prefill (-b); padrão do modelo
  --ubatch N           Micro-lote físico de prefill (-ub); padrão do modelo
  --cache-type-k T     Tipo do KV de chaves: f32 (padrão), q8_0 ou q4_0
  --cache-type-v T     Tipo do KV de valores: f32 (padrão), q8_0 ou q4_0
  --mmproj ARQ          Caminho do mmproj; ativa imagens no chat
  --mtp-file ARQ        GGUF separado só com o bloco MTP do Qwen4
  --vision-backend B   Backend do encoder visual: cpu ou gpu (padrão: segue --backend)";

fn parse_usize(flag: &str, value: Option<&String>) -> Result<usize, String> {
    let value = value.ok_or_else(|| format!("{flag} exige um valor inteiro"))?;
    value
        .parse::<usize>()
        .map_err(|_| format!("valor inválido para {flag}: {value}"))
}

fn parse_backend(flag: &str, value: Option<&String>) -> Result<BackendKind, String> {
    let value = value.ok_or_else(|| format!("{flag} exige cpu, vulkan ou wgpu"))?;
    value
        .parse::<BackendKind>()
        .map_err(|err| format!("valor inválido para {flag}: {err}"))
}

/// Lê o tipo de armazenamento do KV cache (`f32`, `q8_0` ou `q4_0`).
fn parse_kv_dtype(flag: &str, value: Option<&String>) -> Result<KvCacheDtype, String> {
    let value = value.ok_or_else(|| format!("{flag} exige f32, q8_0 ou q4_0"))?;
    KvCacheDtype::parse(value).map_err(|err| format!("valor inválido para {flag}: {err}"))
}

fn parse_args(args: &[String]) -> Result<ServerConfig, String> {
    let Some(first) = args.first() else {
        return Err("informe o arquivo GGUF: lobster-server <arquivo.gguf>".to_owned());
    };
    if first == "-h" || first == "--help" {
        return Err(HELP.to_owned());
    }
    if first.starts_with('-') {
        return Err("informe o arquivo GGUF antes das opções".to_owned());
    }
    let mut config = ServerConfig::new(PathBuf::from(first));
    let mut index = 1;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = args.get(index + 1);
        match flag {
            "--host" => {
                config.host = value
                    .cloned()
                    .ok_or_else(|| "--host exige um endereço".to_owned())?;
            }
            "--port" => {
                let port = parse_usize(flag, value)?;
                config.port = u16::try_from(port)
                    .map_err(|_| format!("porta fora da faixa 0..=65535: {port}"))?;
            }
            "--threads" | "-t" => config.threads = parse_usize(flag, value)?,
            "--backend" => config.backend = parse_backend(flag, value)?,
            "--context" => config.context = parse_usize(flag, value)?,
            "--model" => {
                config.model_name = Some(
                    value
                        .cloned()
                        .ok_or_else(|| "--model exige um nome".to_owned())?,
                );
            }
            "--api-key" => {
                let key = value
                    .cloned()
                    .ok_or_else(|| "--api-key exige uma chave".to_owned())?;
                if key.is_empty() {
                    return Err("--api-key não pode ser vazio".to_owned());
                }
                config.api_key = Some(key);
            }
            "--max-concurrency" => config.max_concurrency = parse_usize(flag, value)?,
            "--batch" => config.batch = Some(parse_usize(flag, value)?),
            "--ubatch" => config.ubatch = Some(parse_usize(flag, value)?),
            "--cache-type-k" => config.cache_type_k = Some(parse_kv_dtype(flag, value)?),
            "--cache-type-v" => config.cache_type_v = Some(parse_kv_dtype(flag, value)?),
            "--mmproj" => {
                config.mmproj = Some(PathBuf::from(
                    value
                        .cloned()
                        .ok_or_else(|| "--mmproj exige um caminho".to_owned())?,
                ));
            }
            "--mtp-file" => {
                config.mtp_file = Some(PathBuf::from(
                    value
                        .cloned()
                        .ok_or_else(|| "--mtp-file exige um caminho".to_owned())?,
                ));
            }
            "--vision-backend" => {
                let raw = value.ok_or_else(|| "--vision-backend exige cpu ou gpu".to_owned())?;
                config.vision_backend = Some(
                    raw.parse::<VisionBackend>()
                        .map_err(|err| format!("valor inválido para {flag}: {err}"))?,
                );
            }
            other => return Err(format!("opção desconhecida: {other}")),
        }
        index += 2;
    }
    if config.threads == 0 {
        return Err("--threads precisa ser maior que zero".to_owned());
    }
    if config.context == 0 {
        return Err("--context precisa ser maior que zero".to_owned());
    }
    if config.batch == Some(0) {
        return Err("--batch precisa ser maior que zero".to_owned());
    }
    if config.ubatch == Some(0) {
        return Err("--ubatch precisa ser maior que zero".to_owned());
    }
    if let (Some(batch), Some(ubatch)) = (config.batch, config.ubatch)
        && batch < ubatch
    {
        return Err("--batch precisa ser maior ou igual a --ubatch".to_owned());
    }
    Ok(config)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--version") {
        println!("lobster-server {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if args.first().map(String::as_str) == Some("--help") {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    }
    let config = match parse_args(&args) {
        Ok(config) => config,
        Err(message) => {
            if message == HELP {
                println!("{HELP}");
                return ExitCode::SUCCESS;
            }
            eprintln!("erro: {message}");
            eprintln!("use `lobster-server --help` para ver as opções disponíveis");
            return ExitCode::from(2);
        }
    };
    match serve(config) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("erro: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn backend_padrao_e_explicito() {
        let config = parse_args(&args(&["modelo.gguf"])).expect("padrão");
        assert_eq!(config.backend, BackendKind::Cpu);

        let config = parse_args(&args(&["modelo.gguf", "--backend", "wgpu"])).expect("wgpu");
        assert_eq!(config.backend, BackendKind::Wgpu);

        assert!(parse_args(&args(&["modelo.gguf", "--backend", "metal"])).is_err());
        assert!(parse_args(&args(&["modelo.gguf", "--backend"])).is_err());
    }

    #[test]
    fn lote_e_tipos_de_kv() {
        let config = parse_args(&args(&[
            "modelo.gguf",
            "--batch",
            "2048",
            "--ubatch",
            "512",
            "--cache-type-k",
            "q4_0",
            "--cache-type-v",
            "q4_0",
        ]))
        .expect("lote e KV válidos");
        assert_eq!(config.batch, Some(2048));
        assert_eq!(config.ubatch, Some(512));
        assert_eq!(config.cache_type_k, Some(KvCacheDtype::Q4_0));
        assert_eq!(config.cache_type_v, Some(KvCacheDtype::Q4_0));

        assert!(parse_args(&args(&["m.gguf", "--batch", "128", "--ubatch", "512"])).is_err());
        assert!(parse_args(&args(&["m.gguf", "--ubatch", "0"])).is_err());
        assert!(parse_args(&args(&["m.gguf", "--cache-type-v", "q5_0"])).is_err());
    }

    #[test]
    fn arquivo_mtp_separado() {
        let config = parse_args(&args(&["modelo.gguf"])).expect("sem MTP separado");
        assert_eq!(config.mtp_file, None);

        let config = parse_args(&args(&[
            "modelo.gguf",
            "--mtp-file",
            "mtp-Qwen4-35B-A3B-Q4_K.gguf",
        ]))
        .expect("arquivo MTP separado");
        assert_eq!(
            config.mtp_file,
            Some(PathBuf::from("mtp-Qwen4-35B-A3B-Q4_K.gguf"))
        );

        assert!(parse_args(&args(&["modelo.gguf", "--mtp-file"])).is_err());
    }

    #[test]
    fn chave_e_limite_de_concorrencia() {
        let config = parse_args(&args(&[
            "modelo.gguf",
            "--api-key",
            "segredo",
            "--max-concurrency",
            "2",
        ]))
        .expect("opções válidas");
        assert_eq!(config.api_key.as_deref(), Some("segredo"));
        assert_eq!(config.max_concurrency, 2);
        assert!(parse_args(&args(&["modelo.gguf", "--api-key"])).is_err());
        assert!(parse_args(&args(&["modelo.gguf", "--api-key", ""])).is_err());
        assert!(parse_args(&args(&["modelo.gguf", "--max-concurrency", "x"])).is_err());
    }
}
