# Lobster

**Lobster** é um motor de inferência em Rust puro e um workspace de computação
tensorial para modelos GGUF. Por padrão roda na CPU, com opção de Vulkan ou
WGPU, e não compila nem liga código C/C++ no motor. O llama.cpp e o ggml são
usados apenas como referência de formatos e algoritmos; o Lobster não é um
wrapper deles.

[English](README.md)

> Estado: alpha (`0.1.0`). O escopo é inferência, não treinamento. Os crates do
> workspace usam `publish = false` e são consumidos como código-fonte ou
> dependência por caminho.

## Recursos

- **Leitura GGUF:** leitor com mmap para arquivo único e multi-shard, com
  metadados e acesso aos tensores.
- **Tokenizers:** SentencePiece e BPE GPT-2 a partir dos metadados do GGUF.
- **Modelos:** Llama, Qwen2, Gemma 4 E2B (denso) e Qwen4 35B-A3B
  (`qwen4exp`, experimental).
- **Pesos:** F32, F16 e formatos quantizados Q8_0, Q4_0, Q4_K, Q5_K, Q6_K,
  IQ4_NL e IQ4_XS. Os kernels de inferência consomem blocos Q8_0, Q4_0, Q4_K e
  Q6_K diretamente; Q5_K é usado na tabela PLE do Gemma 4.
- **Amostragem:** greedy (temperatura 0), temperatura, top-k, top-p, min-p,
  penalidades de repetição/frequência/presença, seed determinística,
  sequências de parada e logprobs por token.
- **Templates de conversa:** RoleTags, ChatML, Gemma 4, Qwen4 e templates
  Jinja arbitrários via `minijinja`.
- **Visão:** Gemma 4 E2B e LLaVA 1.5 com arquivo `mmproj` compatível
  (JPEG/PNG). O encoder visual pode rodar na CPU ou na GPU e cai para a CPU
  com aviso quando a GPU falha.
- **Kernels de CPU:** referência escalar mais caminhos AVX2/FMA/F16C e
  AVX-VNNI quando disponíveis, incluindo repack 8×8 para prefill e pool de
  threads.
- **Backends de GPU:** Vulkan 1.0 via `ash` com shaders WGSL traduzidos para
  SPIR-V no build, e WGPU (`wgpu 27`).
- **CLI e servidor:** `lobster` (`inspect`, `bench`, `generate`, `chat`) e
  `lobster-server` (API HTTP compatível com OpenAI e streaming SSE).

## Build

Requisitos: Rust 1.85 ou mais novo (edição 2024) e Cargo. A inferência em CPU
não exige nenhuma dependência de sistema adicional. O projeto não inclui
modelo; use um arquivo GGUF suportado.

```sh
cargo build --release
./target/release/lobster --help
./target/release/lobster-server --help
```

No Windows os binários são `target\release\lobster.exe` e
`target\release\lobster-server.exe`.

## Uso como biblioteca

Os crates são locais do workspace, então adicione-os como dependência por
caminho (por exemplo,
`lobster-llm-runtime = { path = "../Lobster/crates/lobster-llm-runtime" }`).

Geração mínima com `lobster-llm-runtime`:

```rust
use lobster_llm_gguf::GgufFile;
use lobster_llm_runtime::{GenerationConfig, Runtime};
use lobster_llm_tokenizer::Tokenizer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = "modelo.gguf";
    let gguf = GgufFile::open(path)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let runtime = Runtime::open(path)?;

    let prompt = tokenizer.encode("The capital of France is", true)?;
    let mut session = runtime.new_session(256)?;
    let config = GenerationConfig::greedy(16, tokenizer.eos_token_id());
    let tokens = runtime.generate(&mut session, &prompt, &config, |_token| true)?;
    println!("{}", tokenizer.decode(&tokens)?);
    Ok(())
}
```

Principais pontos de entrada:

- `Runtime::open`, `Runtime::open_with_backend`,
  `Runtime::open_with_threads`.
- `Runtime::new_session`, `Runtime::forward`,
  `Runtime::generate`, `Runtime::generate_prefilled`.
- `SamplingParams`, `GenerationConfig`, `StopSequences`,
  `GenerationTimings`.
- `Runtime::set_vision_backend`, `VisionImage`, `VisionProjector`,
  `VisionPrompt` para prompts multimodais.

## CLI

Os exemplos assumem `lobster` no `PATH` (ou use `./target/release/lobster`).
Rode `lobster --help` para ver todas as opções.

```sh
# Inspecionar metadados e tensores
lobster inspect modelo.gguf

# Medir carga, prefill e decode
lobster bench modelo.gguf --prompt 32 --gen 16 --context 256 --threads 4
lobster bench modelo.gguf --prompt 32 --gen 16 --context 256 --backend vulkan

# Gerar texto (streaming no stdout)
lobster generate modelo.gguf --prompt "The capital of France is" --max 32 --temp 0.8 --top-k 40 --top-p 0.95 --seed 42

# Conversar com o template do modelo (one-shot ou interativo)
lobster chat modelo.gguf --message "Qual é a capital da França?" --max 24 --temp 0
lobster chat modelo.gguf --system "Você é um assistente útil" --max 32 --threads 4

# Geração multimodal (Gemma 4 ou LLaVA 1.5)
lobster generate modelo.gguf --prompt "<image>O que aparece na imagem?" \
  --mmproj mmproj.gguf --image foto.png --max 32 --context 1024 --threads 4
```

Para o Gemma 4 com o assistant em um GGUF separado, informe o assistant com
`--mtp-file`; isso ativa o MTP e `--active-mtp` não é necessário:

```sh
lobster chat gemma4.gguf --mtp-file gemma4-assistant.gguf --mtp-draft 2 \
  --backend vulkan --message "Olá" --max 128 --temp 0
```

Opções comuns:

- `--backend cpu|vulkan|wgpu` (padrão `cpu`).
- `--threads N`, `--context N`, `--max N`.
- `--batch N`, `--ubatch N`, `--cache-type-k f32|q8_0|q4_0`,
  `--cache-type-v f32|q8_0|q4_0`, `--vulkan-cache-mb N`.
- Amostragem: `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`,
  `--frequency-penalty`, `--presence-penalty`, `--repeat-last-n`, `--seed`,
  `--stop`.
- Visão: `--mmproj`, `--image`, `--vision-backend cpu|gpu`.

`generate` e `chat` imprimem o texto gerado no stdout. No fim de cada resposta,
imprimem uma linha curta de métricas no stderr:

```text
prompt: 16 tok (223.24 tok/s) | decode: 2 tok (17.70 tok/s)
```

`bench` imprime tempos e taxas de carga, prefill e decode (`prefill_tok_s`,
`decode_tok_s`). No chat interativo, use `/reset` para limpar o histórico e
`/exit` ou `/quit` para sair.

## Servidor HTTP

O `lobster-server` expõe uma API compatível com OpenAI para um modelo carregado.

```sh
lobster-server modelo.gguf --host 127.0.0.1 --port 8080 --threads 4 \
  --context 1024 --model lobster
```

Opções úteis:

- `--api-key CHAVE`: exige `Authorization: Bearer CHAVE` em `/v1/*`.
- `--max-concurrency N`: limita gerações simultâneas (`0` = sem limite).
- `--backend cpu|vulkan|wgpu`, `--threads N`, `--context N`,
  `--batch N`, `--ubatch N`, `--cache-type-k T`, `--cache-type-v T`.
- `--mmproj ARQ.mmproj` e `--vision-backend cpu|gpu` para habilitar imagens.

Rotas:

- `GET /health` → `{"status":"ok"}`.
- `GET /v1/models` → nome do modelo carregado.
- `POST /v1/chat/completions` → chat completions (JSON ou SSE com `"stream": true`).
- `POST /v1/completions` → text completions (JSON ou SSE com `"stream": true`).

Campos aceitos incluem `messages`/`prompt`, `model`, `max_tokens` (ou
`max_completion_tokens`), `temperature`, `top_p`, `top_k`, `min_p`,
`repeat_penalty` (ou `repetition_penalty`), `frequency_penalty`,
`presence_penalty`, `seed`, `stop`, `logprobs`/`top_logprobs` e `stream`. O
`content` do chat pode ser uma string ou uma lista de partes (`text` e
`image_url` com data URL base64 PNG/JPEG; uma imagem por requisição, exige
`--mmproj`). No chat de texto, o servidor guarda o prefixo da sessão do último
prompt e o reusa quando a requisição seguinte o estende, de modo que um novo
turno processa só os tokens novos (incluindo o estado recorrente do Qwen4).

Exemplo:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"lobster","messages":[{"role":"user","content":"Diga oi"}],"max_tokens":32,"temperature":0}'
```

Respostas sem streaming trazem as contagens de tokens em `usage`. Respostas em
streaming enviam eventos `chat.completion.chunk` (ou `text_completion`) e
terminam com `data: [DONE]`. O chunk final antes de `[DONE]` traz um objeto
`timings`:

```json
{
  "timings": {
    "prompt_n": 8,
    "prompt_ms": 74.2,
    "prompt_per_second": 107.8,
    "predicted_n": 5,
    "predicted_ms": 214.5,
    "predicted_per_second": 18.6
  }
}
```

`prompt_ms` é o tempo até o primeiro token ficar pronto (inclui codificação
visual e prefill quando há imagem). `predicted_per_second` mede os passos de
decode entre tokens gerados; fica `0.0` quando menos de dois tokens são gerados.

## Estrutura do workspace

| Crate | Responsabilidade |
| --- | --- |
| `crates/lobster-core-quant` | Tipos de blocos quantizados, layouts, dequantização de referência e quantizadores |
| `crates/lobster-core-tensor` | Tensores contíguos F32/F16/quantizados, shapes, strides e views |
| `crates/lobster-core-backend` | Contratos de backend, buffers, execução e estatísticas de memória |
| `crates/lobster-core-cpu` | Backend CPU: referência escalar, kernels AVX2/FMA, repack 8×8 e pool de threads |
| `crates/lobster-core-vulkan` | Backend Vulkan (`ash`) com shaders WGSL compilados para SPIR-V |
| `crates/lobster-core-wgpu` | Backend WGPU com shaders WGSL |
| `crates/lobster-llm-gguf` | Leitura, validação e acesso mmap ao GGUF |
| `crates/lobster-llm-tokenizer` | Tokenizers SentencePiece e BPE a partir dos metadados do GGUF |
| `crates/lobster-llm-models` | Configuração, pesos, KV cache e forward (Llama, Qwen2, Gemma 4, Qwen4) |
| `crates/lobster-llm-vision` | Encoders visuais e projetores Gemma 4 e LLaVA 1.5 |
| `crates/lobster-llm-runtime` | Runtime: carga do modelo, seleção de backend, sessões, amostragem, templates e visão |
| `crates/lobster-server` | Servidor HTTP local com API compatível com OpenAI e streaming SSE |
| `crates/lobster-cli` | Binário `lobster` (`inspect`, `bench`, `generate`, `chat`) |

Os crates de núcleo (`lobster-core-*`) não dependem dos crates LLM. O código de
modelos não escolhe backends concretos; o runtime faz essa escolha.

## Ajustes de desempenho

A execução em CPU está sempre disponível e é o caminho de referência. Em
x86_64 com AVX2/FMA, pesos Q8_0 usam o caminho inteiro por padrão; Q4_K, Q6_K e
Q8_0 têm repack 8×8 preparado na carga, compartilhando um orçamento único de
memória (padrão: metade da RAM disponível). Modelos grandes ficam sem repack
automaticamente quando o orçamento não é suficiente.

| Variável | Efeito |
| --- | --- |
| `LOBSTER_Q8_0_INTEGER=0` | Usa o caminho F32 do Q8_0 em vez do inteiro |
| `LOBSTER_REPACK=0` | Desliga todos os repacks 8×8 |
| `LOBSTER_REPACK_MAX_MB=<MiB>` | Define o orçamento único de memória dos repacks |
| `LOBSTER_Q8_0_REPACK=0`, `LOBSTER_Q6_K_REPACK=0` | Desliga um repack específico |
| `LOBSTER_REPACK_LOG=1` | Imprime estatísticas de repack no stderr durante a carga |
| `LOBSTER_Q8_0_VNNI=0`, `LOBSTER_Q4_K_VNNI=0`, `LOBSTER_Q6_K_VNNI=0` | Desliga AVX-VNNI por tipo de peso |
| `LOBSTER_CPU_VNNI=1` | Liga o kernel experimental AVX-VNNI de decode Q6_K bruto |
| `LOBSTER_PREFILL_CHUNK=<N>` | Tamanho do chunk de prefill do Gemma 4 |
| `LOBSTER_VULKAN_CACHE_MB=<MiB>` | Orçamento do cache de pesos Vulkan quando nenhum valor de CLI/servidor é informado |

Medições e detalhes em [docs/q8-llama-gap.md](docs/q8-llama-gap.md),
[docs/q8-0-integer.md](docs/q8-0-integer.md) e
[docs/gemma4.md](docs/gemma4.md).

## Limitações

- O projeto está em alpha; APIs e layouts de arquivo podem mudar.
- O Qwen4 é experimental: no CPU o prefill é em lote por chunks e o decode é
  vetorizado; com Vulkan roda o plano híbrido (delta net, HC, QSA, KV q4_0,
  roteador e especialista compartilhado da MoE e cabeça na GPU;
  especialistas roteados e PLE no CPU). O decode híbrido fica em ~17 tok/s
  (medição em [docs/qwen4-moe.md](docs/qwen4-moe.md), contexto de 256). O MTP
  especulativo (`LOBSTER_QWEN4_MTP=1`) também roda no híbrido, sem ganho
  medido; `--mtp-file` carrega o bloco MTP de um GGUF separado.
- O suporte ao Gemma 4 cobre o caminho denso E2B de texto e imagem; áudio, MoE
  e outras variantes do Gemma 4 não estão implementados.
- Caminhos de GPU dependem de dispositivo e driver Vulkan/WGPU disponíveis; a
  CPU é sempre o fallback.
- O escopo é só inferência. Não há código de treinamento.

## Documentação

- [Gemma 4](docs/gemma4.md), [LLaVA](docs/llava.md), [Qwen4 MoE](docs/qwen4-moe.md)
- [Desempenho em CPU](docs/roadmap-desempenho-cpu.md)
- [Diagnóstico do Q8_0 em CPU](docs/q8-llama-gap.md) e [caminho inteiro do Q8_0](docs/q8-0-integer.md)
- [Aprimoramento do Vulkan](docs/vulkan-aprimoramento.md) e [notas de shaders](docs/notas-shaders-gpu.md)
- [Benchmark de afinidade de CPU](docs/benchmark-afinidade-cpu.md) e [benchmark do pool](docs/benchmark-pool-cpu.md)
- [Regras do projeto](AGENTS.md)

## Desenvolvimento

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo test --release --workspace
# Checagem opcional para Android (exige o target instalado)
cargo check --workspace --target aarch64-linux-android
```

Alguns testes ficam ignorados por padrão porque exigem arquivos de modelo
locais ou referências externas. Rode-os explicitamente com
`cargo test --release ... -- --ignored` e os caminhos ou variáveis descritos em
cada arquivo de teste (por exemplo `LOBSTER_TEST_GGUF`, `LOBSTER_TEST_MMPROJ`,
`LOBSTER_TEST_IMAGE` nos testes e2e do servidor).

`vendor/ggml` e `vendor/llama.cpp` são clones rasos usados apenas para estudo
de formatos e algoritmos. Não são dependências do workspace, não são compilados
e ficam ignorados pelo Git. Qualquer trecho portado mantém os avisos da licença
MIT original.
