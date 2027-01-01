//! Subcomando `generate`: gera texto a partir de um GGUF com amostragem.

use std::io::Write;
use std::path::PathBuf;

use lobster_llm_gguf::GgufSet;
use lobster_llm_runtime::{
    BackendKind, ChatTemplate, GenerationConfig, GenerationTimer, KvCacheDtype, SamplingParams,
    StopSequences, VisionBackend,
};
use lobster_llm_tokenizer::Tokenizer;

use crate::args;

/// Opções do subcomando `lobster generate`.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Caminho do arquivo GGUF.
    pub path: PathBuf,
    /// GGUF do projetor visual LLaVA.
    pub mmproj: Option<PathBuf>,
    /// GGUF assistant separado para Gemma 4 ou Qwen4 (`--mtp-file`).
    pub mtp_file: Option<PathBuf>,
    /// Tokens candidatos por rodada MTP (1 por padrão; de 1 a 16).
    pub mtp_drafts: Option<usize>,
    /// Imagem local inserida no marcador `<image>`.
    pub image: Option<PathBuf>,
    /// Prompt de texto (completion cru, sem template de conversa).
    pub prompt: String,
    /// Máximo de tokens novos.
    pub max_tokens: usize,
    /// Capacidade do KV cache.
    pub context: usize,
    /// Threads do backend CPU.
    pub threads: usize,
    /// Backend concreto (CPU por padrão).
    pub backend: BackendKind,
    /// Backend fixo do encoder visual (`None` segue o backend de texto).
    pub vision_backend: Option<VisionBackend>,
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
}

impl GenerateOptions {
    fn defaults(path: PathBuf, prompt: String) -> Self {
        let threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        Self {
            path,
            mmproj: None,
            mtp_file: None,
            mtp_drafts: None,
            image: None,
            prompt,
            max_tokens: 32,
            context: 512,
            threads,
            backend: BackendKind::Cpu,
            vision_backend: None,
            vulkan_cache_bytes: None,
            batch: None,
            ubatch: None,
            cache_type_k: None,
            cache_type_v: None,
            sampling: SamplingParams::default(),
            stop: Vec::new(),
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
        if self.mmproj.is_some() != self.image.is_some() {
            return Err("--mmproj e --image devem ser informados juntos".to_owned());
        }
        if self.image.is_some() && self.prompt.matches("<image>").count() != 1 {
            return Err("o prompt multimodal exige exatamente um marcador <image>".to_owned());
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

/// Interpreta os argumentos do subcomando `generate`.
///
/// # Errors
///
/// Retorna mensagem de uso ou validação para argumentos inválidos.
pub fn parse(args: &[String]) -> Result<GenerateOptions, String> {
    let Some(first) = args.first() else {
        return Err("uso: lobster generate <arquivo.gguf> --prompt TEXTO [--max N] [--context N] [--threads N] [--backend cpu|vulkan|wgpu] [--vision-backend cpu|gpu] [--vulkan-cache-mb N] [--mtp-file ARQ] [--mtp-draft N] [--temp F] [--top-k N] [--top-p F] [--min-p F] [--repeat-penalty F] [--repeat-last-n N] [--seed N]".to_owned());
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
        if args::apply_sampling(flag, value, &mut options.sampling)? {
            index += 2;
            continue;
        }
        match flag {
            "--prompt" | "-p" => {
                options.prompt = value
                    .cloned()
                    .ok_or_else(|| format!("{flag} exige um texto"))?;
                prompt_set = true;
            }
            "--max" | "-n" => options.max_tokens = args::parse_usize(flag, value)?,
            "--mmproj" => {
                options.mmproj = Some(PathBuf::from(value.ok_or("--mmproj exige um caminho")?))
            }
            "--mtp-file" => options.mtp_file = Some(args::parse_path(flag, value)?),
            "--mtp-draft" => options.mtp_drafts = Some(args::parse_usize(flag, value)?),
            "--image" => {
                options.image = Some(PathBuf::from(value.ok_or("--image exige um caminho")?))
            }
            "--context" => options.context = args::parse_usize(flag, value)?,
            "--threads" | "-t" => options.threads = args::parse_usize(flag, value)?,
            "--backend" => options.backend = args::parse_backend(flag, value)?,
            "--vision-backend" => {
                let value = value.ok_or("--vision-backend exige cpu ou gpu")?;
                options.vision_backend = Some(
                    value
                        .parse::<VisionBackend>()
                        .map_err(|err| format!("valor inválido para {flag}: {err}"))?,
                );
            }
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
    let set = GgufSet::open(&options.path).map_err(|err| err.to_string())?;
    let tokenizer = Tokenizer::from_gguf(set.primary()).map_err(|err| err.to_string())?;
    let mut runtime = args::open_runtime(
        &set,
        options.mtp_file.as_deref(),
        options.backend,
        options.threads,
        options.vulkan_cache_bytes,
    )?;
    if let Some(choice) = options.vision_backend {
        runtime.set_vision_backend(choice);
    }
    args::apply_batch_and_kv(
        &mut runtime,
        options.batch,
        options.ubatch,
        options.cache_type_k,
        options.cache_type_v,
        options.mtp_drafts,
    )?;

    let vision_prompt = if options.mmproj.is_some() {
        let eos_text = tokenizer
            .eos_token_id()
            .and_then(|id| tokenizer.token_text(id))
            .unwrap_or("")
            .to_owned();
        let template = ChatTemplate::from_gguf(set.primary(), &eos_text).ok();
        crate::generate_vision::wrap_prompt(template.as_ref(), &options.prompt)?
    } else {
        options.prompt.clone()
    };
    let vision =
        crate::generate_vision::VisionPrompt::prepare(options, &vision_prompt, &tokenizer)?;
    let prompt_ids = if let Some(vision) = &vision {
        vision.text_tokens()
    } else {
        tokenizer
            .encode(&options.prompt, true)
            .map_err(|err| err.to_string())?
    };
    if prompt_ids.is_empty() && vision.is_none() {
        return Err("o prompt não produziu tokens".to_owned());
    }
    let image_tokens = match &vision {
        Some(v) => v.image_tokens()?,
        None => 0,
    };
    let needed = prompt_ids
        .len()
        .checked_add(image_tokens)
        .and_then(|n| n.checked_add(options.max_tokens))
        .ok_or_else(|| "prompt + max excede o limite representável".to_owned())?;
    let prompt_tokens = prompt_ids.len() + image_tokens;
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
    let mut timer = GenerationTimer::start();
    if let Some(vision) = &vision {
        vision.prefill(&runtime, &mut session)?;
    }
    let config = GenerationConfig {
        max_new_tokens: options.max_tokens,
        sampling: options.sampling.clone(),
        eos_tokens: tokenizer.eog_token_ids(),
    };

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut generated = Vec::new();
    let mut last_text = String::new();
    let mut stops = StopSequences::new(options.stop.clone()).map_err(|err| err.to_string())?;
    let mut on_token = |token| {
        timer.on_token();
        generated.push(token);
        last_text = tokenizer.decode(&generated).unwrap_or_default();
        let (delta, hit) = stops.process(&last_text);
        if !delta.is_empty() {
            let _ = out.write_all(delta.as_bytes());
            let _ = out.flush();
        }
        !hit
    };
    if vision.is_some() {
        runtime.generate_prefilled(&mut session, &prompt_ids, &config, &mut on_token)
    } else {
        runtime.generate(&mut session, &prompt_ids, &config, &mut on_token)
    }
    .map_err(|err| err.to_string())?;
    let tail = stops.flush(&last_text);
    if !tail.is_empty() {
        let _ = out.write_all(tail.as_bytes());
        let _ = out.flush();
    }
    writeln!(out).map_err(|err| err.to_string())?;
    let timings = timer.finish(prompt_tokens, generated.len());
    eprintln!("{}", crate::metrics::line(&timings));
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
        assert_eq!(options.backend, BackendKind::Cpu);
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
            "--backend",
            "wgpu",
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
        assert_eq!(options.backend, BackendKind::Wgpu);
        assert_eq!(options.sampling.temperature, 0.0);
        assert_eq!(options.sampling.top_k, 5);
        assert_eq!(options.sampling.top_p, 0.9);
        assert_eq!(options.sampling.min_p, 0.05);
        assert_eq!(options.sampling.repetition_penalty, 1.2);
        assert_eq!(options.sampling.repeat_last_n, 16);
        assert_eq!(options.sampling.seed, 7);

        let options = parse(&args(&[
            "m.gguf",
            "--prompt",
            "x",
            "--vulkan-cache-mb",
            "256",
        ]))
        .expect("orçamento Vulkan");
        assert_eq!(options.vulkan_cache_bytes, Some(256 << 20));

        let options = parse(&args(&[
            "m.gguf",
            "--prompt",
            "x",
            "--mtp-file",
            "mtp.gguf",
            "--mtp-draft",
            "4",
        ]))
        .expect("arquivo MTP separado");
        assert_eq!(options.mtp_file, Some(PathBuf::from("mtp.gguf")));
        assert_eq!(options.mtp_drafts, Some(4));
        assert!(parse(&args(&["m.gguf", "--prompt", "x", "--mtp-file"])).is_err());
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
        assert!(parse(&args(&["m.gguf", "--prompt", "x", "--mtp-draft", "0"])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", "x", "--backend", "metal"])).is_err());
        assert!(parse(&args(&["m.gguf", "--prompt", "x", "--top-p", "0"])).is_err());
        assert!(
            parse(&args(&[
                "m.gguf",
                "--prompt",
                "x",
                "--vulkan-cache-mb",
                "0"
            ]))
            .is_err()
        );
        assert!(
            parse(&args(&[
                "m.gguf",
                "--prompt",
                "x",
                "--vulkan-cache-mb",
                "x"
            ]))
            .is_err()
        );
    }
}
