# Lobster

Motor de computação tensorial e inferência de modelos GGUF escrito em Rust puro,
com suporte planejado para Windows, Linux e Android.

- Regras obrigatórias do repositório: [AGENTS.md](AGENTS.md)
- Plano: [Plano Lobster - motor de inferência GGUF em Rust puro.md](Plano%20Lobster%20-%20motor%20de%20infer%C3%AAncia%20GGUF%20em%20Rust%20puro.md)
- Acompanhamento das fases: [FASES.md](FASES.md)

## Estrutura do workspace

| Crate | Responsabilidade |
| --- | --- |
| `crates/lobster-core-quant` | Blocos quantizados, layouts e dequantização de referência |
| `crates/lobster-core-tensor` | Tipos, shapes, strides, views, operações e grafo |
| `crates/lobster-core-backend` | Contratos neutros de backend, buffers e execução |
| `crates/lobster-llm-gguf` | Leitura GGUF: cabeçalho, metadados, índices e mmap |
| `crates/lobster-llm-tokenizer` | Tokenizers SentencePiece e BPE GPT-2 a partir dos metadados GGUF |
| `crates/lobster-cli` | CLI `lobster` (`--help`, `--version`, `inspect <arquivo.gguf>`) |

Crates planejados para fases seguintes (`lobster-core-cpu`, `lobster-core-wgpu`,
`lobster-llm-models`, `lobster-llm-runtime`, `lobster-server`, `lobster-ffi`)
serão criados quando houver necessidade concreta.

## Status

- **Fase 0:** concluída — workspace, crates iniciais e CI.
- **Fase 1:** concluída no escopo SPM + BPE GPT-2 — leitor GGUF com
  mmap/validação, CLI `inspect`, tokenizer SentencePiece e BPE (pré-tokenizadores
  `gpt-2`, `llama3`, `qwen2` e aliases), com paridade validada contra vetores do
  llama.cpp. Pré-tokenizadores BPE adicionais ficam como expansão futura.

Detalhes em [FASES.md](FASES.md).

## Uso rápido

```sh
cargo run -p lobster-cli -- inspect caminho/para/modelo.gguf
```

## Código de referência (estudo)

`vendor/ggml` é um clone raso do [ggml](https://github.com/ggml-org/ggml)
(commit `1b7fc2e`, versão 1.3.0) e `vendor/llama.cpp` um clone raso do
[llama.cpp](https://github.com/ggml-org/llama.cpp) (commit `0fd7adf8e96a15903f4d77e452b23c9eddfe1151`),
usados apenas para estudo de formatos, algoritmos e otimizações. Não são
dependências do Lobster, não são compilados pelo workspace e estão ignorados
pelo Git. Qualquer trecho portado deve preservar os avisos da licença MIT do
projeto original (as fixtures do tokenizer em `tests/fixtures/` já incluem
`LICENSE-llama.cpp` e origem documentada).

## Comandos

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo check --workspace --target aarch64-linux-android
# testes opt-in com o TinyLlama em vendor/ (requer o arquivo presente)
cargo test --workspace -- --ignored
```
