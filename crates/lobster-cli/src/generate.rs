//! Subcomando `generate`: gera texto a partir de um GGUF com amostragem.

use std::io::Write;
use std::path::PathBuf;

use lobster_llm_gguf::GgufFile;
use lobster_llm_runtime::{GenerationConfig, Runtime, SamplingParams};
use lobster_llm_tokenizer::Tokenizer;

/// Opções do subcomando `lobster generate`.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Caminho do arquivo GGUF.
    pub path: PathBuf,
    /// Prompt de texto (completion cru, sem template de conversa).
    pub prompt: String,
    /// Máximo de tokens novos.
    pub max_tokens: usize,
    /// Capacidade do KV cache.
    pub context: usize,
    /// Threads do backend CPU.
    pub threads: usize,
    /// Parâmetros de amostragem.
    pub sampling: SamplingParams,
}

impl GenerateOptions {
    fn defaults(path: PathBuf, prompt: String) -> Self {
        let threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        Self {
            path,
            prompt,
            max_tokens: 32,
            context: 512,
            threads,
            sampling: SamplingParams::default(),
        }
    }

    fn validate(&self) -> Result<(), String> {
        if self.threads == 0 {
            return Err("--threads precisa ser maior que zero".to_owned());
        }
        if self.context == 0 {
            return Err("--context precisa ser maior que zero".to_owned());
        }
        if self.prompt.is_empty() {
            return Err("--prompt não pode ser vazio".to_owned());
        }
        self.sampling.validate().map_err(|err| err.to_string())
    }
}

fn parse_usize(flag: &str, value: Option<&String>) -> Result<usize, String> {
    let value = value.ok_or_else(|| format!("{flag} exige um valor inteiro"))?;
    value
        .parse::<usize>()
        .map_err(|_| format!("valor inválido para {flag}: {value}"))
}

fn parse_f32(flag: &str, value: Option<&String>) -> Result<f32, String> {
    let value = value.ok_or_else(|| format!("{flag} exige um valor numérico"))?;
    value
        .parse::<f32>()
        .map_err(|_| format!("valor inválido para {flag}: {value}"))
}

fn parse_u64(flag: &str, value: Option<&String>) -> Result<u64, String> {
    let value = value.ok_or_else(|| format!("{flag} exige um valor inteiro"))?;
    value
        .parse::<u64>()
        .map_err(|_| format!("valor inválido para {flag}: {value}"))
}

/// Interpreta os argumentos do subcomando `generate`.
///
/// # Errors
///
/// Retorna mensagem de uso ou validação para argumentos inválidos.
pub fn parse(args: &[String]) -> Result<GenerateOptions, String> {
    let Some(first) = args.first() else {
        return Err("uso: lobster generate <arquivo.gguf> --prompt TEXTO [--max N] [--context N] [--threads N] [--temp F] [--top-k N] [--top-p F] [--min-p F] [--repeat-penalty F] [--repeat-last-n N] [--seed N]".to_owned());
    };
    if first.starts_with('-') {
        return Err("informe o arquivo GGUF antes das opções".to_owned());
    }
    let mut options = GenerateOptions::defaults(PathBuf::from(first), String::new());
    let mut prompt_set = false;
    let mut index = 1;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = args.get(index + 1);
        match flag {
            "--prompt" | "-p" => {
                options.prompt = value
                    .cloned()
                    .ok_or_else(|| format!("{flag} exige um texto"))?;
                prompt_set = true;
            }
            "--max" | "-n" => options.max_tokens = parse_usize(flag, value)?,
            "--context" => options.context = parse_usize(flag, value)?,
            "--threads" | "-t" => options.threads = parse_usize(flag, value)?,
            "--temp" => options.sampling.temperature = parse_f32(flag, value)?,
            "--top-k" => options.sampling.top_k = parse_usize(flag, value)?,
            "--top-p" => options.sampling.top_p = parse_f32(flag, value)?,
            "--min-p" => options.sampling.min_p = parse_f32(flag, value)?,
            "--repeat-penalty" => options.sampling.repetition_penalty = parse_f32(flag, value)?,
            "--repeat-last-n" => options.sampling.repeat_last_n = parse_usize(flag, value)?,
            "--seed" => options.sampling.seed = parse_u64(flag, value)?,
            other => return Err(format!("opção desconhecida em generate: {other}")),
        }
        index += 2;
    }
    if !prompt_set {
        return Err("informe o prompt com --prompt TEXTO".to_owned());
    }
    options.validate()?;
    Ok(options)
}

/// Executa a geração, imprimindo o texto em streaming na saída padrão.
///
/// # Errors
///
/// Retorna mensagem legível para erros de carregamento, tokenização, contexto
/// ou execução.
pub fn run(options: &GenerateOptions) -> Result<(), String> {
    options.validate()?;
    let gguf = GgufFile::open(&options.path).map_err(|err| err.to_string())?;
    let tokenizer = Tokenizer::from_gguf(&gguf).map_err(|err| err.to_string())?;
    let runtime =
        Runtime::from_gguf_with_threads(&gguf, options.threads).map_err(|err| err.to_string())?;

    let prompt_ids = tokenizer
        .encode(&options.prompt, true)
        .map_err(|err| err.to_string())?;
    if prompt_ids.is_empty() {
        return Err("o prompt não produziu tokens".to_owned());
    }
    let needed = prompt_ids
        .len()
        .checked_add(options.max_tokens)
        .ok_or_else(|| "prompt + max excede o limite representável".to_owned())?;
    if needed > options.context {
        return Err(format!(
            "contexto insuficiente: prompt tem {} tokens e max={} (use --context pelo menos {needed})",
            prompt_ids.len(),
            options.max_tokens
        ));
    }

    let mut session = runtime
        .new_session(options.context)
        .map_err(|err| err.to_string())?;
    let config = GenerationConfig {
        max_new_tokens: options.max_tokens,
        sampling: options.sampling.clone(),
        eos_token: tokenizer.eos_token_id(),
    };

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut generated = Vec::new();
    let mut printed = String::new();
    runtime
        .generate(&mut session, &prompt_ids, &config, |token| {
            generated.push(token);
            let text = tokenizer.decode(&generated).unwrap_or_default();
            if let Some(delta) = text.strip_prefix(&printed) {
                if !delta.is_empty() {
                    let _ = out.write_all(delta.as_bytes());
                    let _ = out.flush();
                }
            }
            printed = text;
            true
        })
        .map_err(|err| err.to_string())?;
    writeln!(out).map_err(|err| err.to_string())?;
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
        let options = parse(&args(&["modelo.gguf", "--prompt", "Olá"])).expect("padrões");
        assert_eq!(options.path, PathBuf::from("modelo.gguf"));
        assert_eq!(options.prompt, "Olá");
        assert_eq!(options.max_tokens, 32);
        assert_eq!(options.context, 512);
        assert!(options.threads >= 1);
        assert_eq!(options.sampling, SamplingParams::default());

        let options = parse(&args(&[
            "m.gguf",
            "-p",
            "teste",
            "-n",
            "8",
            "--context",
            "64",
            "-t",
            "2",
            "--temp",
            "0",
            "--top-k",
            "5",
            "--top-p",
            "0.9",
            "--min-p",
            "0.05",
            "--repeat-penalty",
            "1.2",
            "--repeat-last-n",
            "16",
            "--seed",
            "7",
        ]))
        .expect("opções válidas");
        assert_eq!(options.max_tokens, 8);
        assert_eq!(options.context, 64);
        assert_eq!(options.threads, 2);
        assert_eq!(options.sampling.temperature, 0.0);
        assert_eq!(options.sampling.top_k, 5);
        assert_eq!(options.sampling.top_p, 0.9);
        assert_eq!(options.sampling.min_p, 0.05);
        assert_eq!(options.sampling.repetition_penalty, 1.2);
        assert_eq!(options.sampling.repeat_last_n, 16);
        assert_eq!(options.sampling.seed, 7);
    }

    #[test]
    fn argumentos_invalidos() {
        assert!(parse(&args(&[])).is_err());
        assert!(parse(&args(&["--prompt", "x"])).is_err());
        assert!(parse(&args(&["m.gguf"])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", ""])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", "x", "--desconhecida", "1"])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", "x", "--temp", "abc"])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", "x", "--temp", "-1"])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", "x", "--threads", "0"])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", "x", "--top-p", "0"])).is_err());
    }
}
