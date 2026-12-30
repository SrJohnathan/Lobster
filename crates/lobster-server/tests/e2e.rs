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
        .set_read_timeout(Some(Duration::from_secs(300)))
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

// Codifica bytes em base64 padrão para montar a data URL da imagem.
fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let a = chunk[0];
        let b = *chunk.get(1).unwrap_or(&0);
        let c = *chunk.get(2).unwrap_or(&0);
        out.push(ALPHABET[(a >> 2) as usize] as char);
        out.push(ALPHABET[((a & 3) << 4 | b >> 4) as usize] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[((b & 15) << 2 | c >> 6) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[(c & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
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

    let stream_body = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"temperature":0,"stream":true}"#;
    let sse = request(
        port,
        "POST",
        "/v1/chat/completions",
        Some("Bearer segredo"),
        stream_body,
    );
    assert!(sse.starts_with("HTTP/1.1 200"), "{sse}");
    assert!(sse.contains("text/event-stream"), "{sse}");
    assert!(sse.contains("\"timings\":{"), "{sse}");
    assert!(sse.contains("\"prompt_n\":"), "{sse}");
    assert!(sse.contains("\"prompt_per_second\":"), "{sse}");
    assert!(sse.contains("\"predicted_n\":"), "{sse}");
    assert!(sse.contains("\"predicted_per_second\":"), "{sse}");
    assert!(sse.contains("data: [DONE]"), "{sse}");

    let completion_body = r#"{"prompt":"Hi","max_tokens":2,"temperature":0,"stream":true}"#;
    let sse_completion = request(
        port,
        "POST",
        "/v1/completions",
        Some("Bearer segredo"),
        completion_body,
    );
    assert!(
        sse_completion.starts_with("HTTP/1.1 200"),
        "{sse_completion}"
    );
    assert!(
        sse_completion.contains("text/event-stream"),
        "{sse_completion}"
    );
    assert!(sse_completion.contains("\"timings\":{"), "{sse_completion}");
    assert!(
        sse_completion.contains("\"prompt_per_second\":"),
        "{sse_completion}"
    );
    assert!(
        sse_completion.contains("\"predicted_per_second\":"),
        "{sse_completion}"
    );
    assert!(sse_completion.contains("data: [DONE]"), "{sse_completion}");
}

#[test]
#[ignore = "requer LOBSTER_TEST_GGUF, LOBSTER_TEST_MMPROJ e LOBSTER_TEST_IMAGE"]
fn servidor_responde_chat_multimodal() {
    let path =
        PathBuf::from(std::env::var_os("LOBSTER_TEST_GGUF").expect("defina LOBSTER_TEST_GGUF"));
    let mmproj =
        PathBuf::from(std::env::var_os("LOBSTER_TEST_MMPROJ").expect("defina LOBSTER_TEST_MMPROJ"));
    let image =
        PathBuf::from(std::env::var_os("LOBSTER_TEST_IMAGE").expect("defina LOBSTER_TEST_IMAGE"));
    let port = free_port();
    let mut config = ServerConfig::new(path);
    config.host = "127.0.0.1".to_owned();
    config.port = port;
    config.context = 1024;
    config.mmproj = Some(mmproj);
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

    let bytes = std::fs::read(&image).expect("ler imagem");
    let mime = match image.extension().and_then(|ext| ext.to_str()) {
        Some("jpg" | "jpeg" | "JPG" | "JPEG") => "image/jpeg",
        _ => "image/png",
    };
    let url = format!("data:{mime};base64,{}", base64_encode(&bytes));
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Descreva a imagem."},
            {"type": "image_url", "image_url": {"url": url}}
        ]}],
        "max_tokens": 1,
        "temperature": 0
    })
    .to_string();
    let chat = request(port, "POST", "/v1/chat/completions", None, &body);
    assert!(chat.starts_with("HTTP/1.1 200"), "{chat}");
    assert!(chat.contains("\"choices\""), "{chat}");
    assert!(!chat.contains("\"content\":\"\""), "{chat}");
}
