//! Testes de integração do binário `lobster`.

mod common;

use std::process::Command;

use common::{minimal_gguf, write_temp};

/// Executa o binário compilado com os argumentos informados.
fn lobster(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_lobster"))
        .args(args)
        .output()
        .expect("o binário lobster deve iniciar")
}

#[test]
fn help_exibe_uso_e_retorna_sucesso() {
    let output = lobster(&["--help"]);

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Uso:"));
    assert!(stdout.contains("--version"));
    assert!(stdout.contains("inspect"));
}

#[test]
fn sem_argumentos_exibe_ajuda() {
    let output = lobster(&[]);

    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("Uso:"));
}

#[test]
fn version_exibe_nome_e_versao_do_pacote() {
    let output = lobster(&["--version"]);

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(
        stdout.trim(),
        concat!("lobster ", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn argumento_desconhecido_retorna_codigo_2() {
    let output = lobster(&["--inexistente"]);

    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("argumento desconhecido"));
}

#[test]
fn inspect_lista_metadados_e_tensores() {
    let file = write_temp(&minimal_gguf());
    let path = file.path().to_str().expect("caminho UTF-8");
    let output = lobster(&["inspect", path]);

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("GGUF: v3"));
    assert!(stdout.contains("Alinhamento: 32"));
    assert!(stdout.contains("Metadados: 3"));
    assert!(stdout.contains("Tensores: 1"));
    assert!(stdout.contains("general.architecture = \"llama\""));
    assert!(stdout.contains("general.alignment = 32"));
    assert!(stdout.contains("tokenizer.ggml.tokens = array<string>[2]"));
    assert!(stdout.contains("w | f32 | [4] | 4 elementos | offset 0 | 16 bytes"));
}

#[test]
fn inspect_sem_arquivo_retorna_codigo_2() {
    let output = lobster(&["inspect"]);

    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("informe o arquivo"));
}

#[test]
fn inspect_com_argumentos_extras_retorna_codigo_2() {
    let output = lobster(&["inspect", "a.gguf", "b.gguf"]);

    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("uso: lobster inspect"));
}

#[test]
fn inspect_arquivo_inexistente_retorna_codigo_1() {
    let output = lobster(&["inspect", "nao_existe_este_arquivo.gguf"]);

    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).starts_with("erro:"));
}

#[test]
fn inspect_arquivo_invalido_retorna_codigo_1() {
    let file = write_temp(b"isto nao e gguf");
    let path = file.path().to_str().expect("caminho UTF-8");
    let output = lobster(&["inspect", path]);

    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("assinatura inválida"));
}

#[test]
fn bench_sem_arquivo_retorna_codigo_2() {
    let output = lobster(&["bench"]);

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("uso: lobster bench"));
}

#[test]
fn bench_com_opcao_invalida_retorna_codigo_2() {
    let output = lobster(&["bench", "modelo.gguf", "--threads", "0"]);

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--threads precisa ser maior que zero"));
}

#[test]
fn generate_sem_prompt_retorna_codigo_2() {
    let output = lobster(&["generate", "modelo.gguf"]);

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--prompt"));
}

#[test]
fn generate_arquivo_inexistente_retorna_codigo_1() {
    let output = lobster(&["generate", "nao_existe_este_arquivo.gguf", "--prompt", "oi"]);

    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).starts_with("erro:"));
}

#[test]
fn chat_sem_arquivo_retorna_codigo_2() {
    let output = lobster(&["chat"]);

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("uso: lobster chat"));
}

#[test]
fn chat_arquivo_inexistente_retorna_codigo_1() {
    let output = lobster(&["chat", "nao_existe_este_arquivo.gguf", "--message", "oi"]);

    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).starts_with("erro:"));
}
