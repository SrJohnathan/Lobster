# Fases do Lobster

Acompanhamento das fases definidas no plano. Regras de execução e definição de
concluído: [AGENTS.md](AGENTS.md). Plano completo:
[Plano Lobster - motor de inferência GGUF em Rust puro.md](Plano%20Lobster%20-%20motor%20de%20infer%C3%AAncia%20GGUF%20em%20Rust%20puro.md).

Uma fase só é marcada como **Concluída** quando todos os itens do critério de
pronto forem atendidos e validados.

## Visão geral

| Fase | Entrega | Critério de pronto | Status |
| --- | --- | --- | --- |
| 0 | Workspace, crates iniciais e CI | Todos os crates iniciais compilam nos targets definidos | **Concluída** (Linux/WSL pendente) |
| 1 | `lobster-llm-gguf`, tokenizer e CLI de inspeção | Metadados/tensores validados; tokens iguais aos do llama.cpp em textos de teste | **Em andamento** |
| 2 | Core mínimo e CPU escalar F32/F16 | Um Llama pequeno gera logits próximos aos do llama.cpp; comparação por operador/camada | Pendente |
| 3 | Quantização Q8_0, Q4_0, Q4_K e Q6_K | Resultados numéricos dentro da tolerância definida; saída greedy comparável em prompts curtos | Pendente |
| 4 | CPU SIMD e multithread | AVX2/NEON comparados ao escalar; benchmark registrado contra llama.cpp | Pendente |
| 5 | Android ARM64 | CLI ou app mínimo gera texto em aparelho real, com RAM e temperatura medidas | Pendente |
| 6 | Runtime e servidor | Streaming, cancelamento, API OpenAI-compatible e suporte inicial a Qwen | Pendente |
| 7 | `lobster-core-wgpu` | Backend executa operações corretas e supera CPU em pelo menos um cenário desktop e um dispositivo móvel testados | Pendente |

## Fase 0 — Workspace, crates iniciais e CI

**Status:** Concluída (com validação Linux/WSL pendente)

Entregas:

- [x] Workspace Cargo com `resolver = "3"`, `edition = "2024"`, `rust-version = "1.85"`, `publish = false`.
- [x] Crates iniciais com as fronteiras de dependência do plano:
  - `lobster-core-quant` (sem dependências)
  - `lobster-core-tensor` (depende de `lobster-core-quant`)
  - `lobster-core-backend` (depende de `lobster-core-tensor`)
  - `lobster-llm-gguf` (sem dependências de crates do workspace)
  - `lobster-cli` (binário `lobster`)
- [x] Lints compartilhados: `missing_docs = "warn"`, `unsafe_op_in_unsafe_fn = "deny"`, `clippy::all = "warn"`.
- [x] Formatação (`rustfmt.toml` com LF, `.gitattributes`) e `.gitignore`.
- [x] CI em `.github/workflows/ci.yml`: `fmt`, `clippy -D warnings` e `test` em Ubuntu e Windows; `cargo check` para `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu` e `aarch64-linux-android`.
- [x] `cargo fmt --check`, `clippy`, `test` e `check --target aarch64-linux-android` executados localmente (Windows).

Pendências:

- [ ] Validar build/testes em Linux via WSL (decisão do usuário: fazer em outro momento).
- [ ] `cargo check --target aarch64-unknown-linux-gnu` localmente (target não instalado; coberto no CI).

## Fase 1 — Leitor GGUF, tokenizer e CLI de inspeção

**Status:** Em andamento

Entregas concluídas:

- [x] `lobster-llm-gguf`: leitura com mmap (`memmap2`, Rust puro) e validação completa:
  - assinatura `GGUF`, versões 2 e 3 (v1 e versões futuras rejeitadas);
  - metadados com todos os tipos escalares e arrays homogêneos, chaves únicas, não vazias e sem NUL;
  - strings UTF-8 com comprimento validado contra o arquivo antes de alocar;
  - índice de tensores com nomes únicos (limite de 64 bytes), até 4 dimensões, multiplicação verificada, tipo ggml conhecido e primeira dimensão múltipla do bloco;
  - `general.alignment` (padrão 32, precisa ser potência de dois U32);
  - offsets de tensor alinhados e dentro da seção de dados;
  - erros recuperáveis (`GgufError`) sem panic, inclusive para arquivos truncados em qualquer posição.
- [x] `lobster-cli`: subcomando `lobster inspect <arquivo.gguf>` exibindo versão, alinhamento, offset dos dados, metadados e tensores (nome, tipo, dimensões, elementos, offset e tamanho).
- [x] Testes: 28 no `lobster-llm-gguf` (parsing válido, todos os escalares, alinhamento, versões, truncamentos, limites, overflow e entradas inválidas) e 9 no `lobster-cli`.

Pendências:

- [ ] Criar `lobster-llm-tokenizer` (BPE GPT-2 e SentencePiece a partir dos metadados GGUF).
- [ ] Validar tokens contra o llama.cpp em textos de teste (critério de pronto da fase).
- [ ] Testar `lobster inspect` em um arquivo GGUF real (os testes atuais usam fixtures sintéticas).

## Fase 2 — Core mínimo e CPU escalar F32/F16

**Status:** Pendente

Escopo:

- Core tensorial mínimo (`lobster-core-tensor`), contrato de backend (`lobster-core-backend`) e backend CPU escalar (`lobster-core-cpu`).
- Operações iniciais: produto matriz-vetor, RMSNorm, RoPE, atenção, SwiGLU e KV cache.
- Um Llama pequeno gera logits próximos aos do llama.cpp, com comparação por operador/camada.

## Fase 3 — Quantização Q8_0, Q4_0, Q4_K e Q6_K

**Status:** Pendente

Escopo:

- Implementar Q8_0 primeiro, depois Q4_0, Q4_K e Q6_K.
- Dequantização de referência e kernels consumindo blocos quantizados diretamente.
- Vetores de teste e comparação com o ggml; evitar expandir pesos inteiros para F32 no caminho de inferência.

## Fase 4 — CPU SIMD e multithread

**Status:** Pendente

Escopo:

- AVX2 e NEON com dispatch em runtime; comparar com kernels escalares.
- Avaliar blocagem, intercalação, pool persistente e layouts de pesos após medir.
- Benchmark registrado contra o llama.cpp.

## Fase 5 — Android ARM64

**Status:** Pendente

Escopo:

- Testar em aparelho Android real; medir RAM, tempo de carga, aquecimento, consumo e núcleos grandes/pequenos.
- Validar JNI/ABI (`lobster-ffi`) somente quando a integração exigir.

## Fase 6 — Runtime e servidor

**Status:** Pendente

Escopo:

- Consolidar `lobster-llm-runtime`: carregamento, seleção de backend, KV cache, sampling, templates de conversa, streaming e cancelamento.
- Adicionar `lobster-server` com API compatível com OpenAI.
- Implementar Qwen depois que Llama estiver estável.

## Fase 7 — Backend WGPU

**Status:** Pendente

Escopo:

- Implementar `lobster-core-wgpu` como crate independente; começar por produto de matrizes.
- Medir transferência, dispatch, sincronização, memória GPU e tempo total; manter CPU como fallback.
- Só iniciar depois de existir caminho CPU correto e mensurável.

## Decisões registradas

- **2026-12-24 — Formato do workspace:** edition 2024, `rust-version = "1.85"`, `publish = false`; licença ainda não definida.
- **2026-12-24 — `memmap2`:** dependência do `lobster-llm-gguf` para mmap somente-leitura. É Rust puro (sem compilar C/C++) e usa apenas APIs do sistema operacional.
- **2026-12-24 — `tempfile`:** dependência apenas de desenvolvimento para fixtures de teste; não entra no motor.
- **2026-12-24 — GGUF v1:** rejeitado, acompanhando o llama.cpp atual; apenas versões 2 e 3 são aceitas.
- **2026-12-24 — Strings GGUF:** exigidas como UTF-8 válido, conforme a especificação; strings inválidas retornam erro.
- **2026-12-24 — Alinhamento de tensores:** cada offset de tensor precisa ser múltiplo de `general.alignment`; offsets fora da seção de dados são rejeitados.
- **2026-12-24 — Dependência do CLI:** `lobster-cli` depende diretamente de `lobster-llm-gguf` para o `inspect`; passará a consumir `lobster-llm-runtime` quando ele existir.
- **2026-12-24 — Código de estudo:** `vendor/ggml` é apenas referência (clone raso do ggml v1.3.0), ignorado pelo Git e fora do workspace.

## Histórico

- **2026-12-24:** Fase 0 concluída; Fase 1 iniciada com leitor GGUF, CLI `inspect` e testes.
