# Front de teste do lobster-server

Um `index.html` único, sem dependências, para testar o `lobster-server`
pelo navegador: chat com streaming token a token, bloco de raciocínio
recolhível, métricas de prompt/decode em tok/s vindas do `timings` do
chunk final, modelo buscado em `/v1/models` e status via `/health`.

## Como abrir

1. Sobe o servidor na tua máquina, por exemplo:

   ```bash
   cargo run --release -p lobster-server -- modelo.gguf --port 8080
   ```

2. Abre o `index.html` no navegador, direto do disco (dois cliques).
   A URL base já vem `http://127.0.0.1:8080`; se o servidor estiver em
   outra porta ou máquina, troca no campo e clica em "Testar conexão".
3. Se o servidor usa `--api-key`, cola a chave no campo próprio; ela vai
   como `Authorization: Bearer <chave>` e fica salva no navegador.

Enter envia, Shift+Enter quebra linha. "Parar" aborta a geração no
cliente. O histórico inteiro vai em cada requisição, então o segundo
turno exercita o reuso de prefixo do servidor.

## CORS: já está liberado, não precisa patch

Conferi o código atual de `crates/lobster-server` na `master`: o CORS já
existe. As respostas JSON e SSE mandam
`Access-Control-Allow-Origin: *` com `content-type, authorization` nos
headers permitidos, e o preflight `OPTIONS` é respondido com 204 em
`server.rs`. Ou seja, o arquivo aberto via `file://` conversa com
`http://127.0.0.1:8080` sem bloqueio. Nada a aplicar.

## Opcional: servir o front na rota `/` do próprio servidor

Se um dia quiser abrir `http://127.0.0.1:8080/` e cair no front, sem
arquivo solto, o patch mínimo é este (não aplicado, só sugestão).
Coloca o `index.html` em `crates/lobster-server/src/index.html` e:

Em `crates/lobster-server/src/http.rs`, ao lado de `write_json`:

```rust
/// Escreve uma resposta HTML completa com `Connection: close`.
pub(crate) fn write_html(stream: &mut TcpStream, body: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}
```

Em `crates/lobster-server/src/server.rs`, no `match` de rotas de
`handle_connection`, antes do braço de método não permitido:

```rust
("GET", "/") => http::write_html(&mut stream, include_str!("index.html")),
```

A rota `/` fica fora do `/v1/`, então não pede API key; as chamadas do
front continuam pedindo, como hoje. O custo é o HTML embutido no
binário (dezenas de KB) e recompilar para atualizar o front.
