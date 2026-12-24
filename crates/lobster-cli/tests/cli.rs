//! Testes de integração do binário `lobster`.

use std::process::Command;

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
