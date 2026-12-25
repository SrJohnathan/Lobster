# Lobster

Motor de computação tensorial e inferência de modelos GGUF escrito em Rust puro,
com suporte planejado para Windows, Linux e Android.

- Regras obrigatórias do repositório: [AGENTS.md](AGENTS.md)
- Plano: [Plano Lobster - motor de inferência GGUF em Rust puro.md](Plano%20Lobster%20-%20motor%20de%20infer%C3%AAncia%20GGUF%20em%20Rust%20puro.md)
- Acompanhamento das fases: [FASES.md](FASES.md)
- Features futuras: [FUTURO.md](FUTURO.md)

## Estrutura do workspace

| Crate | Responsabilidade |
| --- | --- |
| `crates/lobster-core-quant` | Blocos quantizados Q8_0/Q4_0/Q4_K/Q6_K, dequantização e quantizadores de referência |
| `crates/lobster-core-tensor` | Tensor contíguo F32/F16 e quantizado, `Shape`, `F16` e erros |
| `crates/lobster-core-backend` | Contrato neutro de backend e execução de operações |
| `crates/lobster-core-cpu` | Backend CPU escalar, kernels AVX2/FMA (Q4_K/Q6_K × Q8_K) e pool próprio `SpinPool` |
| `crates/lobster-core-vulkan` | Backend GPU Vulkan 1.0 via `ash`, com shaders WGSL traduzidos para SPIR-V em tempo de build |
| `crates/lobster-core-wgpu` | Backend GPU WGPU (`wgpu 27`, Vulkan/DX12), com WGSL compilado pelo próprio WGPU |
| `crates/lobster-llm-gguf` | Leitura GGUF: cabeçalho, metadados, índices e mmap |
| `crates/lobster-llm-tokenizer` | Tokenizers SentencePiece e BPE GPT-2 a partir dos metadados GGUF |
| `crates/lobster-llm-models` | Configuração, pesos, KV cache e forward Llama/Qwen2 (denso/quantizado, incremental e prefill em lote) |
| `crates/lobster-llm-runtime` | Carregamento, seleção de backend (CPU padrão, Vulkan/WGPU opcionais), sessões, amostragem, templates de conversa e geração com streaming/cancelamento |
| `crates/lobster-server` | Servidor HTTP local com API OpenAI-compatible (chat/completions, SSE streaming) |
| `crates/lobster-cli` | CLI `lobster` (`inspect`, `bench`, `generate`, `chat`) |

Crate planejado para fase seguinte (`lobster-ffi`) será criado quando houver
necessidade concreta.

## Status

- **Fase 0:** concluída — workspace, crates iniciais e CI.
- **Fase 1:** concluída no escopo SPM + BPE GPT-2 — leitor GGUF com
  mmap/validação, CLI `inspect`, tokenizer SentencePiece e BPE (pré-tokenizadores
  `gpt-2`, `llama3`, `qwen2` e aliases), com paridade validada contra vetores do
  llama.cpp. Pré-tokenizadores BPE adicionais ficam como expansão futura.
- **Fase 2:** concluída no escopo F32/F16 — Core tensorial (`F32`/`F16`),
  contrato de backend, CPU escalar (mat_vec, RMSNorm, RoPE, atenção GQA,
  SwiGLU, soma e embedding), modelos Llama com KV cache e runtime mínimo com
  geração greedy. O forward é validado contra uma referência independente em
  modelo sintético.
- **Fase 3:** concluída — blocos quantizados com dequantização de referência,
  tensores quantizados, kernels de `mat_vec` e `embedding` consumindo blocos
  diretamente na CPU, carregamento de pesos quantizados no Llama e execução com
  o TinyLlama real (`Q4_K_M`). A paridade foi validada contra o llama.cpp
  compilado localmente (`llama-debug`/`llama-completion`): logits com
  `rel_l2 = 0,0167` e `cosine = 0,99986`, top-1 e sequência greedy de 8 tokens
  idênticos.
- **Fase 4:** parcial — kernels AVX2/FMA para Q4_K/Q6_K × Q8_K com dispatch em
  runtime, kernels bloqueados de 4 tokens no prefill, pool próprio `SpinPool`
  (`--threads`), prefill em lote com atenção causal (chunks de 64 tokens),
  comando `lobster bench` e benchmark registrado no TinyLlama Q4_K_M (4–6
  threads: decode ~29,1–29,7 tok/s contra ~31,6–33,8 do llama.cpp; prefill
  ~98,9–110,0 contra ~119–130 tok/s) e carga zero-copy dos pesos quantizados
  via mmap (carga ~0,015–0,04 s, ~630 MB menos de RAM; o primeiro prefill
  absorve os page faults). Pendentes: NEON (validar em ARM) e repack Q6_K_8
  (o repack Q4_K 8×8 já está implementado e usa ~455 MB de RAM extra no
  TinyLlama Q4_K_M). A Fase 5 (Android) foi adiada por decisão do usuário.
- **Fase 6:** concluída no escopo inicial — runtime com amostragem (temperatura,
  top-k, top-p, min-p, penalidades de repetição/frequência/presença, seed),
  `StopSequences`, streaming/cancelamento, EOS, templates de conversa
  (`RoleTags`/TinyLlama e `ChatMl`), suporte inicial a Qwen2 (RoPE Neox + viés
  Q/K/V, validado com modelo sintético), CLI `lobster generate`/`lobster chat`
  e `lobster-server` OpenAI-compatible (`/v1/chat/completions`,
  `/v1/completions`, SSE, `stop`, `/v1/models`, `/health`). Extensões futuras:
  validação com GGUF Qwen real, `logprobs`, Jinja arbitrário, auth e limites no
  servidor.
- **Fase 7:** concluída no escopo inicial e integrada como opção explícita —
  backends GPU independentes `lobster-core-vulkan` (Vulkan 1.0 via `ash`,
  SPIR-V gerado no build com `naga`, buffers `DEVICE_LOCAL` + staging) e
  `lobster-core-wgpu` (`wgpu 27` em Vulkan/DX12), com o mesmo catálogo de 11
  shaders WGSL, operações densas/quantizadas/atenção, validação de limites,
  métricas por fase, cache LRU de pesos (orçamento padrão de 1 GiB), pool de
  buffers temporários/staging, upload Vulkan em pipeline, plano de execução
  residente nos dois backends (um submit por forward), KV cache persistente na
  GPU e pré-carga em lote de pesos. O shader quantizado usa chunks de 32 valores
  com leituras de 32 bits e `vec4<f32>`. CLI e servidor aceitam
  `--backend cpu|vulkan|wgpu` (CPU continua padrão e fallback). Validados contra
  o CPU e no TinyLlama real no RX 7600: os três backends produzem o mesmo
  último token greedy; o Vulkan mede ~115/102 tok/s (prefill/decode) contra
  ~75/33 do CPU em 4 threads, e o WGPU ~153/66 tok/s (a carga ~1,5 s inclui
  upload dos pesos e warmup de pipelines); há variação conforme a carga do
  ambiente. Notas em
  [docs/notas-shaders-gpu.md](docs/notas-shaders-gpu.md).

Detalhes em [FASES.md](FASES.md).

## Uso rápido

```sh
cargo run -p lobster-cli -- inspect caminho/para/modelo.gguf
cargo run --release -p lobster-cli -- bench caminho/para/modelo.gguf --prompt 16 --gen 8 --context 64 --threads 4
cargo run --release -p lobster-cli -- bench caminho/para/modelo.gguf --prompt 16 --gen 8 --context 64 --backend vulkan
cargo run --release -p lobster-cli -- generate caminho/para/modelo.gguf --prompt "The capital of France is" --max 16 --backend wgpu --temp 0
cargo run --release -p lobster-cli -- generate caminho/para/modelo.gguf --prompt "The capital of France is" --max 16 --threads 4 --temp 0
cargo run --release -p lobster-cli -- generate caminho/para/modelo.gguf --prompt "The capital of France is" --max 32 --threads 4 --temp 0.8 --top-k 40 --top-p 0.95 --seed 42
cargo run --release -p lobster-cli -- chat caminho/para/modelo.gguf --system "You are a helpful assistant" --message "What is the capital of France?" --max 24 --threads 4 --temp 0
cargo run --release -p lobster-cli -- chat caminho/para/modelo.gguf --max 32 --threads 4 --temp 0.8 --seed 42
cargo run --release -p lobster-server -- caminho/para/modelo.gguf --port 8080 --threads 4 --context 1024 --model meu-modelo --backend cpu
# POST http://127.0.0.1:8080/v1/chat/completions (JSON ou stream SSE) e /v1/completions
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
# benchmarks de produto de matrizes GPU contra CPU (1024x1024, lote 4)
cargo run --release -p lobster-core-vulkan --example bench_product_vulkan -- 1024 1024 4 20
cargo run --release -p lobster-core-wgpu --example bench_product_wgpu -- 1024 1024 4 20
# testes opt-in com o TinyLlama em vendor/ (requer o arquivo presente)
cargo test --workspace -- --ignored
# inferência com o TinyLlama real (mais rápida em release)
cargo test --release -p lobster-llm-runtime --test tinyllama -- --ignored --nocapture
# paridade de logits com o llama.cpp (requer logits gerados por llama-debug em target/llamacpp-ref/)
cargo test --release -p lobster-llm-runtime --test llamacpp_parity -- --ignored --nocapture
```
