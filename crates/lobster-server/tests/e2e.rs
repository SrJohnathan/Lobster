//! Teste e2e opt-in do servidor HTTP com um GGUF real.
//!
//! Requer `LOBSTER_TEST_GGUF` apontando para um GGUF com tokenizer e template
//! de conversa. Execute com:
//! `LOBSTER_TEST_GGUF=<caminho> cargo test -p lobster-server --test e2e -- --ignored`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use lobster_server::{ServerConfig, serve};

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("porta livre");
    listener.local_addr().expect("endereço local").port()
}

fn request(port: u16, method: &str, path: &str, auth: Option<&str>, body: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("conectar");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("timeout");
    let auth_header = auth
        .map(|value| format!("Authorization: {value}\r\n"))
        .unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{auth_header}Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("escrever requisição");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("ler resposta");
    response
}

#[test]
#[ignore = "requer LOBSTER_TEST_GGUF com um GGUF real"]
fn servidor_autentica_e_responde_chat() {
    let path =
        PathBuf::from(std::env::var_os("LOBSTER_TEST_GGUF").expect("defina LOBSTER_TEST_GGUF"));
    let port = free_port();
    let mut config = ServerConfig::new(path);
    config.host = "127.0.0.1".to_owned();
    config.port = port;
    config.threads = 2;
    config.context = 64;
    config.api_key = Some("segredo".to_owned());
    config.max_concurrency = 1;
    thread::spawn(move || {
        let _ = serve(config);
    });

    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            break;
        }
        assert!(Instant::now() < deadline, "servidor não subiu");
        thread::sleep(Duration::from_millis(50));
    }

    let health = request(port, "GET", "/health", None, "");
    assert!(health.starts_with("HTTP/1.1 200"), "{health}");

    let unauthorized = request(port, "GET", "/v1/models", None, "");
    assert!(unauthorized.starts_with("HTTP/1.1 401"), "{unauthorized}");
    let wrong = request(port, "GET", "/v1/models", Some("Bearer errado"), "");
    assert!(wrong.starts_with("HTTP/1.1 401"), "{wrong}");
    let models = request(port, "GET", "/v1/models", Some("Bearer segredo"), "");
    assert!(models.starts_with("HTTP/1.1 200"), "{models}");
    assert!(models.contains("\"object\":\"list\""), "{models}");

    let body = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":1,"temperature":0,"logprobs":true,"top_logprobs":2}"#;
    let chat = request(
        port,
        "POST",
        "/v1/chat/completions",
        Some("Bearer segredo"),
        body,
    );
    assert!(chat.starts_with("HTTP/1.1 200"), "{chat}");
    assert!(chat.contains("\"choices\""), "{chat}");
    assert!(chat.contains("\"logprobs\":{\"content\":["), "{chat}");
}
