# Lobster

Motor independente de inferência de modelos GGUF e computação tensorial,
desenvolvido em Rust. O projeto está em **alpha (0.1.0)** e prioriza a execução
em CPU, a quantização e a separação entre operações tensoriais e modelos.

O Lobster usa o llama.cpp e o ggml como referências para formatos e algoritmos.
Sua arquitetura é própria e o runtime não depende desses projetos. A meta é
oferecer um motor Rust para Windows, Linux e Android, com backends opcionais
de GPU. A validação de cada plataforma ainda está em andamento.

## Recursos

- Leitura de GGUF por mmap e tokenização SentencePiece/BPE.
- Inferência Llama e Qwen2, com suporte ao Gemma 4 E2B denso (prefill em lote, atenção e GELU/RoPE vetorizados no CPU).
- Qwen4 35B-A3B (`qwen4exp`): MoE, multi-shard, hyper-connections, delta net, QSA e PLE, em CPU. O prefill é sequencial e o decode é escalar, então o desempenho fica abaixo do llama.cpp; veja os números em [docs/qwen4-moe.md](docs/qwen4-moe.md).
- Geração de texto, chat, amostragem e streaming.
- Entrada visual inicial para Gemma 4 E2B e LLaVA 1.5 com mmproj compatível.
- CPU com caminhos escalares e SIMD (AVX2/FMA/F16C e AVX-VNNI quando disponível): Q8_0 inteiro com repack 8×8 e GEMM de 4 tokens, K-quants com Q8_K e repack 8×8 (Q4_K/Q6_K) no prefill, atenção com janela (AVX2 + paralela por cabeças), SwiGLU/GELU/RoPE vetorizados, `mat_vec` denso AVX2 e pool próprio.
- Backends opcionais Vulkan e WGPU, CLI e servidor HTTP compatível com a API OpenAI.

Os formatos, arquiteturas e backends têm níveis diferentes de validação.
Consulte [Gemma 4](docs/gemma4.md), [LLaVA](docs/llava.md) e
[FASES.md](FASES.md) para limites e resultados.

## Documentação

- [Plano do projeto](Plano%20Lobster%20-%20motor%20de%20infer%C3%AAncia%20GGUF%20em%20Rust%20puro.md)
- [Fases](FASES.md) e [recursos futuros](FUTURO.md)
- [Desempenho em CPU](docs/roadmap-desempenho-cpu.md)
- [Plano de aprimoramento do Vulkan](docs/vulkan-aprimoramento.md)
- [Diagnóstico e resolução do Q8_0 em CPU](docs/q8-llama-gap.md)
- [Teste de afinidade no i5-13400F](docs/benchmark-afinidade-cpu.md)
- [Regras de contribuição](AGENTS.md)

## Estrutura do workspace

| Crate | Responsabilidade |
| --- | --- |
| `crates/lobster-core-quant` | Blocos quantizados Q8_0/Q4_0/Q4_K/Q6_K, dequantização e quantizadores de referência |
| `crates/lobster-core-tensor` | Tensor contíguo F32/F16 e quantizado, `Shape`, `F16` e erros |
| `crates/lobster-core-backend` | Contrato neutro de backend e execução de operações |
| `crates/lobster-core-cpu` | Backend CPU escalar, kernels AVX2/FMA (Q8_0, Q4_0, Q4_K/Q6_K × Q8_K), atenção/SwiGLU vetorizados e pool próprio `SpinPool` |
| `crates/lobster-core-vulkan` | Backend GPU Vulkan 1.0 via `ash`, com shaders WGSL traduzidos para SPIR-V em tempo de build |
| `crates/lobster-core-wgpu` | Backend GPU WGPU (`wgpu 27`, Vulkan/DX12), com WGSL compilado pelo próprio WGPU |
| `crates/lobster-llm-gguf` | Leitura GGUF: cabeçalho, metadados, índices e mmap |
| `crates/lobster-llm-tokenizer` | Tokenizers SentencePiece e BPE GPT-2 a partir dos metadados GGUF |
| `crates/lobster-llm-models` | Configuração, pesos, KV cache e forward Llama/Qwen2/Gemma 4/Qwen4 |
| `crates/lobster-llm-vision` | Encoders visuais e projeção de embeddings |
| `crates/lobster-llm-runtime` | Carregamento, seleção de backend (CPU padrão, Vulkan/WGPU opcionais), sessões, amostragem, templates de conversa e geração com streaming/cancelamento |
| `crates/lobster-server` | Servidor HTTP local com API OpenAI-compatible (chat/completions, SSE streaming) |
| `crates/lobster-cli` | CLI `lobster` (`inspect`, `bench`, `generate`, `chat`) |

Crate planejado para fase seguinte (`lobster-ffi`) será criado quando houver
necessidade concreta.

## Estado do projeto

O workspace está em desenvolvimento ativo. O caminho CPU é a referência
obrigatória. A paridade numérica e o desempenho são verificados por formato,
modelo e backend. A comparação com llama.cpp depende da configuração e do
hardware utilizados.

Em `x86_64` com AVX2/FMA, pesos Q8_0 usam por padrão o produto inteiro
(ativações quantizadas em Q8_0, como o llama.cpp). Q4_K, Q6_K e Q8_0 têm
repack 8×8 preparado na carga e GEMM de 4 tokens no prefill, com AVX-VNNI
quando disponível: Q4_K e Q8_0 mantêm o tamanho original do peso; o Q6_K
repackado é expandido (~30,5% maior) e usado só no prefill — no decode um
token, o Q6_K bruto é mais barato em banda e permanece no kernel AVX2. Os
três repacks compartilham um orçamento único (padrão: metade da RAM
disponível; a carga guarda estado, bytes usados, limite e motivo em
`repack_stats()` e só imprime no stderr com `LOBSTER_REPACK_LOG=1`; modelos
grandes ficam sem repack automaticamente). O Q8_0 inteiro difere ~1,4% nos
logits do caminho F32 exato. Para voltar o Q8_0 ao caminho F32 use
`LOBSTER_Q8_0_INTEGER=0`; para desligar todos os repacks use
`LOBSTER_REPACK=0` (ou `LOBSTER_REPACK_MAX_MB=0`); para desligar só um deles
use `LOBSTER_Q8_0_REPACK=0` ou `LOBSTER_Q6_K_REPACK=0`; para ajustar o
orçamento use `LOBSTER_REPACK_MAX_MB=<MiB>`; para desligar VNNI use
`LOBSTER_Q8_0_VNNI=0`, `LOBSTER_Q4_K_VNNI=0` ou `LOBSTER_Q6_K_VNNI=0`.
O fallback permanece ativo em CPUs sem AVX2.
Detalhes e medições (com llama.cpp compilado com AVX-VNNI) em
[docs/q8-llama-gap.md](docs/q8-llama-gap.md),
[docs/q8-0-integer.md](docs/q8-0-integer.md) e
[docs/gemma4.md](docs/gemma4.md).

O kernel Q6_K bruto (decode) mantém um experimento AVX-VNNI desativado por
padrão porque o microbenchmark local favoreceu AVX2; para experimentá-lo,
defina `LOBSTER_CPU_VNNI=1` antes de iniciar o processo.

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
# Opcional: --api-key CHAVE (Authorization: Bearer) e --max-concurrency N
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
