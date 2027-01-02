# Lobster

<img src="./lob.png" width="200px">

**Lobster** is a pure-Rust inference engine and tensor workspace for GGUF
models. It runs models on the CPU by default, optionally on Vulkan or WGPU, and
does not compile or link C/C++ into the engine. llama.cpp and ggml are used
only as references for formats and algorithms; Lobster is not a wrapper around
them.

[Português (Brasil)](README_PTBR.md)

> Status: alpha (`0.1.0`). Scope is inference, not training. The workspace
> crates use `publish = false` and are consumed as source or path dependencies.

## Features

- **GGUF loading:** mmap reader for single files and multi-shard sets, with
  metadata and tensor access.
- **Tokenizers:** SentencePiece and BPE GPT-2 built from GGUF metadata.
- **Models:** Llama, Qwen2, Gemma 4 E2B (dense) and Qwen4 35B-A3B
  (`qwen4exp`, experimental).
- **Weights:** F32, F16 and quantized formats Q8_0, Q4_0, Q4_K, Q5_K, Q6_K,
  IQ4_NL and IQ4_XS. Inference kernels consume Q8_0, Q4_0, Q4_K and Q6_K
  blocks directly; Q5_K is used for the Gemma 4 PLE table.
- **Sampling:** greedy (temperature 0), temperature, top-k, top-p, min-p,
  repetition/frequency/presence penalties, deterministic seed, stop sequences
  and per-token logprobs.
- **Chat templates:** RoleTags, ChatML, Gemma 4, Qwen4 and arbitrary Jinja
  templates through `minijinja`.
- **Vision:** Gemma 4 E2B and LLaVA 1.5 with a compatible `mmproj` file
  (JPEG/PNG). The visual encoder can run on CPU or GPU and falls back to CPU
  with a warning when the GPU fails.
- **CPU kernels:** scalar reference plus AVX2/FMA/F16C and AVX-VNNI paths when
  available, including 8×8 repacking for prefill and a thread pool.
- **GPU backends:** Vulkan 1.0 via `ash` with WGSL shaders translated to
  SPIR-V at build time, and WGPU (`wgpu 27`).
- **CLI and server:** `lobster` (`inspect`, `bench`, `generate`, `chat`) and
  `lobster-server` (OpenAI-compatible HTTP API with SSE streaming).

## Build

Requirements: Rust 1.85 or newer (edition 2024) and Cargo. CPU inference has no
extra system requirement. A model is not included; use any supported GGUF file.

```sh
cargo build --release
./target/release/lobster --help
./target/release/lobster-server --help
```

On Windows the binaries are `target\release\lobster.exe` and
`target\release\lobster-server.exe`.

## Use as a library

The crates are workspace-local, so add them as path dependencies (for example,
`lobster-llm-runtime = { path = "../Lobster/crates/lobster-llm-runtime" }`).

Minimal generation with `lobster-llm-runtime`:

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

Main entry points:

- `Runtime::open`, `Runtime::open_with_backend`,
  `Runtime::open_with_threads`.
- `Runtime::new_session`, `Runtime::forward`,
  `Runtime::generate`, `Runtime::generate_prefilled`.
- `SamplingParams`, `GenerationConfig`, `StopSequences`,
  `GenerationTimings`.
- `Runtime::set_vision_backend`, `VisionImage`, `VisionProjector`,
  `VisionPrompt` for multimodal prompts.

## CLI

Examples assume `lobster` is on `PATH` (or use `./target/release/lobster`).
Run `lobster --help` for all options.

```sh
# Inspect metadata and tensors
lobster inspect modelo.gguf

# Benchmark load, prefill and decode
lobster bench modelo.gguf --prompt 32 --gen 16 --context 256 --threads 4
lobster bench modelo.gguf --prompt 32 --gen 16 --context 256 --backend vulkan

# Generate text (streamed to stdout)
lobster generate modelo.gguf --prompt "The capital of France is" --max 32 --temp 0.8 --top-k 40 --top-p 0.95 --seed 42

# Chat with the model template (one-shot or interactive)
lobster chat modelo.gguf --message "What is the capital of France?" --max 24 --temp 0
lobster chat modelo.gguf --system "You are a helpful assistant" --max 32 --threads 4

# Multimodal generation (Gemma 4 or LLaVA 1.5)
lobster generate modelo.gguf --prompt "<image>What is in the image?" \
  --mmproj mmproj.gguf --image foto.png --max 32 --context 1024 --threads 4
```

For Gemma 4 with the assistant in a separate GGUF, pass the assistant with
`--mtp-file`; this enables MTP, so `--active-mtp` is not needed:

```sh
lobster chat gemma4.gguf --mtp-file gemma4-assistant.gguf --mtp-draft 2 \
  --backend vulkan --message "Hello" --max 128 --temp 0
```

Common flags:

- `--backend cpu|vulkan|wgpu` (default `cpu`).
- `--threads N`, `--context N`, `--max N`.
- `--batch N`, `--ubatch N`, `--cache-type-k f32|q8_0|q4_0`,
  `--cache-type-v f32|q8_0|q4_0`, `--vulkan-cache-mb N`.
- Sampling: `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`,
  `--frequency-penalty`, `--presence-penalty`, `--repeat-last-n`, `--seed`,
  `--stop`.
- Vision: `--mmproj`, `--image`, `--vision-backend cpu|gpu`.

`generate` and `chat` print the generated text to stdout. At the end of each
response they print a short metrics line to stderr:

```text
prompt: 16 tok (223.24 tok/s) | decode: 2 tok (17.70 tok/s)
```

`bench` prints load, prefill and decode times and rates
(`prefill_tok_s`, `decode_tok_s`). In interactive chat, use `/reset` to clear
history and `/exit` or `/quit` to leave.

## HTTP server

`lobster-server` serves an OpenAI-compatible API for one loaded model.

```sh
lobster-server modelo.gguf --host 127.0.0.1 --port 8080 --threads 4 \
  --context 1024 --model lobster
```

Useful options:

- `--api-key CHAVE`: require `Authorization: Bearer CHAVE` on `/v1/*`.
- `--max-concurrency N`: limit simultaneous generations (`0` = unlimited).
- `--backend cpu|vulkan|wgpu`, `--threads N`, `--context N`,
  `--batch N`, `--ubatch N`, `--cache-type-k T`, `--cache-type-v T`.
- `--mmproj ARQ.mmproj` and `--vision-backend cpu|gpu` to enable images.

Routes:

- `GET /health` → `{"status":"ok"}`.
- `GET /v1/models` → loaded model name.
- `POST /v1/chat/completions` → chat completions (JSON or SSE with `"stream": true`).
- `POST /v1/completions` → text completions (JSON or SSE with `"stream": true`).

Supported request fields include `messages`/`prompt`, `model`, `max_tokens`
(or `max_completion_tokens`), `temperature`, `top_p`, `top_k`, `min_p`,
`repeat_penalty` (or `repetition_penalty`), `frequency_penalty`,
`presence_penalty`, `seed`, `stop`, `logprobs`/`top_logprobs` and `stream`.
Chat `content` may be a string or an array of parts (`text` and `image_url`
with a base64 PNG/JPEG data URL; one image per request, requires `--mmproj`).
For text chat, the server keeps the last prompt's session prefix and reuses it
when the next request extends that prompt, so a new turn only processes the
new tokens (including the Qwen4 recurrent state).

Example:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"lobster","messages":[{"role":"user","content":"Diga oi"}],"max_tokens":32,"temperature":0}'
```

Non-streaming responses include token counts in `usage`. Streaming responses
send `chat.completion.chunk` (or `text_completion`) events and end with
`data: [DONE]`. The final chunk before `[DONE]` carries a `timings` object:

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

`prompt_ms` is the time until the first token is ready (including visual
encoding and prefill when present). `predicted_per_second` measures decode
steps between generated tokens; it is `0.0` when fewer than two tokens are
generated.

## Workspace layout

| Crate | Responsibility |
| --- | --- |
| `crates/lobster-core-quant` | Quantized block types, layouts, reference dequantization and quantizers |
| `crates/lobster-core-tensor` | Contiguous F32/F16/quantized tensors, shapes, strides and views |
| `crates/lobster-core-backend` | Backend traits, buffers, execution contracts and memory stats |
| `crates/lobster-core-cpu` | CPU backend: scalar reference, AVX2/FMA kernels, 8×8 repack and thread pool |
| `crates/lobster-core-vulkan` | Vulkan backend (`ash`) with WGSL shaders compiled to SPIR-V |
| `crates/lobster-core-wgpu` | WGPU backend with WGSL shaders |
| `crates/lobster-llm-gguf` | GGUF reading, validation and mmap access |
| `crates/lobster-llm-tokenizer` | SentencePiece and BPE tokenizers from GGUF metadata |
| `crates/lobster-llm-models` | Model configs, weights, KV cache and forwards (Llama, Qwen2, Gemma 4, Qwen4) |
| `crates/lobster-llm-vision` | Gemma 4 and LLaVA 1.5 visual encoders and projectors |
| `crates/lobster-llm-runtime` | Runtime: model loading, backend selection, sessions, sampling, chat templates and vision dispatch |
| `crates/lobster-server` | Local HTTP server with OpenAI-compatible API and SSE streaming |
| `crates/lobster-cli` | `lobster` binary (`inspect`, `bench`, `generate`, `chat`) |

Core crates (`lobster-core-*`) do not depend on LLM crates. Model code does not
choose concrete backends; the runtime does.

## Performance switches

CPU execution is always available and is the reference path. On x86_64 with
AVX2/FMA, Q8_0 weights use the integer path by default; Q4_K, Q6_K and Q8_0
have 8×8 repacks prepared on load, sharing one memory budget (default: half of
available RAM). Large models automatically skip repacking when the budget is
not enough.

| Variable | Effect |
| --- | --- |
| `LOBSTER_Q8_0_INTEGER=0` | Use the F32 Q8_0 path instead of integer Q8_0 |
| `LOBSTER_REPACK=0` | Disable all 8×8 repacks |
| `LOBSTER_REPACK_MAX_MB=<MiB>` | Set the shared repack memory budget |
| `LOBSTER_Q8_0_REPACK=0`, `LOBSTER_Q6_K_REPACK=0` | Disable one specific repack |
| `LOBSTER_REPACK_LOG=1` | Print repack statistics to stderr on load |
| `LOBSTER_Q8_0_VNNI=0`, `LOBSTER_Q4_K_VNNI=0`, `LOBSTER_Q6_K_VNNI=0` | Disable AVX-VNNI per weight type |
| `LOBSTER_CPU_VNNI=1` | Enable the experimental AVX-VNNI raw Q6_K decode kernel |
| `LOBSTER_PREFILL_CHUNK=<N>` | Gemma 4 prefill chunk size |
| `LOBSTER_VULKAN_CACHE_MB=<MiB>` | Vulkan weight cache budget when no CLI/server budget is given |

Measurements and details are in [docs/q8-llama-gap.md](docs/q8-llama-gap.md),
[docs/q8-0-integer.md](docs/q8-0-integer.md) and
[docs/gemma4.md](docs/gemma4.md).

## Limitations

- The project is alpha; APIs and file layouts may change.
- Qwen4 is experimental: the CPU path uses chunked batch prefill and
  vectorized decode, and with Vulkan it runs the hybrid plan (delta net, HC,
  QSA, KV q4_0, MoE router and shared expert, and head on the GPU; routed
  experts and PLE on the CPU). Hybrid decode reaches ~17 tok/s (measured in
  [docs/qwen4-moe.md](docs/qwen4-moe.md), at a context of 256). Speculative
  MTP (`LOBSTER_QWEN4_MTP=1`) also runs on the hybrid path, with no measured
  gain; `--mtp-file` loads the MTP block from a separate GGUF.
- Gemma 4 support covers the dense E2B text and image path; audio, MoE and
  other Gemma 4 variants are not implemented.
- GPU paths depend on available Vulkan/WGPU devices and drivers; CPU is always
  the fallback.
- Only inference is in scope. There is no training code.

## Documentation

- [Gemma 4](docs/gemma4.md), [LLaVA](docs/llava.md), [Qwen4 MoE](docs/qwen4-moe.md)
- [CPU performance roadmap](docs/roadmap-desempenho-cpu.md)
- [Q8_0 CPU gap analysis](docs/q8-llama-gap.md) and [Q8_0 integer path](docs/q8-0-integer.md)
- [Vulkan improvements](docs/vulkan-aprimoramento.md) and [shader notes](docs/notas-shaders-gpu.md)
- [CPU affinity benchmark](docs/benchmark-afinidade-cpu.md) and [pool benchmark](docs/benchmark-pool-cpu.md)
- [Project rules](AGENTS.md)

## Development

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo test --release --workspace
# Optional Android compile check (requires the Android target installed)
cargo check --workspace --target aarch64-linux-android
```

Some tests are ignored by default because they need local model files or
external references. Run them explicitly with `cargo test --release ... -- --ignored`
and the paths or environment variables described in each test file (for
example `LOBSTER_TEST_GGUF`, `LOBSTER_TEST_MMPROJ`, `LOBSTER_TEST_IMAGE` for
the server e2e tests).

`vendor/ggml` and `vendor/llama.cpp` are shallow clones used only for format
and algorithm study. They are not workspace dependencies, are not compiled,
and are ignored by Git. Any ported code keeps the original MIT license notices.
