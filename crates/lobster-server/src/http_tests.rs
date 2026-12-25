use std::io::Cursor;

use super::*;

#[test]
fn le_requisicao_com_corpo_e_query() {
    let raw = "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\nhello";
    let mut reader = Cursor::new(raw.as_bytes());
    let request = read_request(&mut reader)
        .expect("ler requisição")
        .expect("requisição presente");
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(request.body, b"hello");
}

#[test]
fn conexao_vazia_retorna_none() {
    let mut reader = Cursor::new(Vec::<u8>::new());
    assert!(read_request(&mut reader).expect("ler").is_none());
}

#[test]
fn content_length_invalido_ou_grande_falha() {
    let raw = "POST / HTTP/1.1\r\nContent-Length: abc\r\n\r\n";
    assert!(read_request(&mut Cursor::new(raw.as_bytes())).is_err());
    let raw = "POST / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n";
    assert!(read_request(&mut Cursor::new(raw.as_bytes())).is_err());
}
