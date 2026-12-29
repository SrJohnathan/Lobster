use super::*;

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

#[test]
fn padroes_e_opcoes() {
    let options = parse(&args(&["modelo.gguf"])).expect("padrões");
    assert_eq!(options.path, PathBuf::from("modelo.gguf"));
    assert_eq!(options.system, None);
    assert_eq!(options.message, None);
    assert_eq!(options.max_tokens, 32);
    assert_eq!(options.context, 512);
    assert!(options.threads >= 1);

    let options = parse(&args(&[
        "m.gguf",
        "--system",
        "Você é útil",
        "--message",
        "Oi",
        "-n",
        "8",
        "--context",
        "64",
        "-t",
        "2",
        "--temp",
        "0.5",
        "--top-k",
        "10",
        "--seed",
        "7",
    ]))
    .expect("opções válidas");
    assert_eq!(options.system.as_deref(), Some("Você é útil"));
    assert_eq!(options.message.as_deref(), Some("Oi"));
    assert_eq!(options.max_tokens, 8);
    assert_eq!(options.context, 64);
    assert_eq!(options.threads, 2);
    assert_eq!(options.sampling.temperature, 0.5);
    assert_eq!(options.sampling.top_k, 10);
    assert_eq!(options.sampling.seed, 7);

    let options = parse(&args(&[
        "m.gguf",
        "--reasoning-effort",
        "low",
        "--enable-thinking",
        "false",
        "--preserve-thinking",
        "false",
    ]))
    .expect("opções de raciocínio");
    assert_eq!(options.reasoning_effort, Some(ReasoningEffort::Low));
    assert_eq!(options.enable_thinking, Some(false));
    assert!(!options.preserve_thinking);

    let options = parse(&args(&["m.gguf", "--vulkan-cache-mb", "1024"])).expect("orçamento Vulkan");
    assert_eq!(options.vulkan_cache_bytes, Some(1024 << 20));
}

#[test]
fn argumentos_invalidos() {
    assert!(parse(&args(&[])).is_err());
    assert!(parse(&args(&["--message", "x"])).is_err());
    assert!(parse(&args(&["m.gguf", "--message", ""])).is_err());
    assert!(parse(&args(&["m.gguf", "--desconhecida", "1"])).is_err());
    assert!(parse(&args(&["m.gguf", "--temp", "-1"])).is_err());
    assert!(parse(&args(&["m.gguf", "--threads", "0"])).is_err());
    assert!(parse(&args(&["m.gguf", "--max", "x"])).is_err());
    assert!(parse(&args(&["m.gguf", "--reasoning-effort", "extremo"])).is_err());
    assert!(parse(&args(&["m.gguf", "--enable-thinking", "talvez"])).is_err());
    assert!(parse(&args(&["m.gguf", "--vulkan-cache-mb", "0"])).is_err());
    assert!(parse(&args(&["m.gguf", "--vulkan-cache-mb", "x"])).is_err());
}
