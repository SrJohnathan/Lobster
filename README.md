# Lobster

Motor de computação tensorial e inferência de modelos GGUF escrito em Rust puro,
com suporte planejado para Windows, Linux e Android.

- Regras obrigatórias do repositório: [AGENTS.md](AGENTS.md)
- Plano e fases: [Plano Lobster - motor de inferência GGUF em Rust puro.md](Plano%20Lobster%20-%20motor%20de%20infer%C3%AAncia%20GGUF%20em%20Rust%20puro.md)

## Estrutura do workspace

| Crate | Responsabilidade |
| --- | --- |
| `crates/lobster-core-quant` | Blocos quantizados, layouts e dequantização de referência |
| `crates/lobster-core-tensor` | Tipos, shapes, strides, views, operações e grafo |
| `crates/lobster-core-backend` | Contratos neutros de backend, buffers e execução |
| `crates/lobster-llm-gguf` | Leitura GGUF: cabeçalho, metadados, índices e mmap |
| `crates/lobster-cli` | CLI `lobster` (atualmente só `--help` e `--version`) |

Crates planejados para fases seguintes (`lobster-core-cpu`, `lobster-core-wgpu`,
`lobster-llm-tokenizer`, `lobster-llm-models`, `lobster-llm-runtime`,
`lobster-server`, `lobster-ffi`) serão criados quando houver necessidade concreta.

## Status

Fase 0 concluída: workspace, crates iniciais e CI. Nenhuma funcionalidade de
inferência ou leitura GGUF foi implementada ainda.

## Código de referência (estudo)

`vendor/ggml` é um clone raso do [ggml](https://github.com/ggml-org/ggml)
(commit `1b7fc2e`, versão 1.3.0) usado apenas para estudo de formatos,
algoritmos e otimizações. Não é dependência do Lobster, não é compilado pelo
workspace e está ignorado pelo Git. Qualquer trecho portado deve preservar os
avisos da licença MIT do projeto original.

## Comandos

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo check --workspace --target aarch64-linux-android
```
