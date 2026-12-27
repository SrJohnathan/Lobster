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
| 1 | `lobster-llm-gguf`, tokenizer e CLI de inspeção | Metadados/tensores validados; tokens iguais aos do llama.cpp em textos de teste | **Concluída** (escopo SPM + BPE GPT-2) |
| 2 | Core mínimo e CPU escalar F32/F16 | Um Llama pequeno gera logits próximos aos do llama.cpp; comparação por operador/camada | **Concluída** (escopo F32/F16; paridade direta com llama.cpp validada com TinyLlama na Fase 3) |
| 3 | Quantização Q8_0, Q4_0, Q4_K e Q6_K | Resultados numéricos dentro da tolerância definida; saída greedy comparável em prompts curtos | **Concluída** |
| 4 | CPU SIMD e multithread | AVX2/NEON comparados ao escalar; benchmark registrado contra llama.cpp | **Parcial** (AVX2/FMA, threads, prefill em lote, kernels bloqueados de 4 tokens, repack Q4_K 8×8 e carga zero-copy concluídos; NEON e repack Q6_K_8 pendentes) |
| 5 | Android ARM64 | CLI ou app mínimo gera texto em aparelho real, com RAM e temperatura medidas | Adiada por decisão do usuário (pendente) |
| 6 | Runtime e servidor | Streaming, cancelamento, API OpenAI-compatible e suporte inicial a Qwen | **Concluída** (escopo inicial; validação com GGUF Qwen real, `logprobs`, Jinja completo e auth ficam como extensões) |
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

**Status:** Concluída (escopo SPM + BPE GPT-2; pré-tokenizadores adicionais listados como pendências)

Entregas concluídas:

- [x] `lobster-llm-gguf`: leitura com mmap (`memmap2`, Rust puro) e validação completa:
  - assinatura `GGUF`, versões 2 e 3 (v1 e versões futuras rejeitadas);
  - metadados com todos os tipos escalares e arrays homogêneos, chaves únicas, não vazias e sem NUL;
  - strings UTF-8 com comprimento validado contra o arquivo antes de alocar;
  - índice de tensores com nomes únicos (limite de 64 bytes), até 4 dimensões, multiplicação verificada, tipo ggml conhecido e primeira dimensão múltipla do bloco;
  - `general.alignment` (padrão 32, precisa ser potência de dois U32);
  - offsets de tensor alinhados e dentro da seção de dados;
  - erros recuperáveis (`GgufError`) sem panic, inclusive para arquivos truncados em qualquer posição.
- [x] `lobster-llm-tokenizer`: tokenizer SentencePiece (`tokenizer.ggml.model = "llama"`):
  - vocabulário carregado dos metadados GGUF (`tokens`, `scores`, `token_type`), com validação de ids especiais e fallback de tokens de byte `<0xXX>`;
  - `encode`/`encode_with_special` seguindo o algoritmo do llama.cpp (particionamento de tokens especiais, espaço escapado para `▁`, merge guloso por score com desempate pelo índice esquerdo, `rev_merge`, fallback de bytes);
  - `decode`/`decode_bytes` com remoção do espaço inicial conforme `add_space_prefix` e omissão de BOS/EOS/controle;
  - metadados `add_bos_token`, `add_eos_token`, `add_space_prefix` e `metaspace.prepend_scheme` (`never`/`first`/`always`).
- [x] Paridade do tokenizer SPM com o llama.cpp: fixtures MIT de `vendor/llama.cpp/models/` versionadas em `crates/lobster-llm-tokenizer/tests/fixtures/llama-spm/` (`.inp`/`.out`), comparação token a token em todos os casos.
- [x] BPE estilo GPT-2 (`tokenizer.ggml.model = "gpt2"`):
  - leitura de `tokenizer.ggml.merges` como ranks `(esquerda, direita)`;
  - pré-tokenizadores `gpt-2`, `llama3` e `qwen2` (e aliases mapeados pelo llama.cpp), portados de `unicode_split_gpt2`/`unicode_split_llama3`/`unicode_split_qwen2`;
  - codificação de bytes do GPT-2, mesclagem gulosa por rank com fila de prioridade (empate pelo índice esquerdo), `ignore_merges` e fallback de bytes;
  - decodificação de volta para bytes com o alfabeto GPT-2 e omissão de BOS/EOS/controle;
  - dependência `unicode-general-category` (Rust puro) para categorias `\p{L}`/`\p{N}`; espaços via `char::is_whitespace`;
  - paridade validada com fixtures do llama.cpp para `gpt-2`, `llama-bpe`, `qwen2` e `mpt` (4 testes).
- [x] `lobster-cli`: subcomando `lobster inspect <arquivo.gguf>` exibindo versão, alinhamento, offset dos dados, metadados e tensores (nome, tipo, dimensões, elementos, offset e tamanho).
- [x] Testes: 28 no `lobster-llm-gguf` (parsing válido, todos os escalares, alinhamento, versões, truncamentos, limites, overflow e entradas inválidas), 31 no `lobster-llm-tokenizer` (paridade SPM e BPE, comportamento de encode/decode, erros de metadados/vocabulário/merges), 9 no `lobster-cli` e 1 doctest; 2 testes opt-in (`#[ignore]`) com o TinyLlama real.
- [x] Testado com arquivo real `vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` (668 MB — o arquivo é Q4_K_M, não Q8 como anotado antes): `lobster inspect` lista 23 metadados e 201 tensores; testes opt-in validam tensores/alinhamento e o tokenizer (`cargo test --workspace -- --ignored`).

Pendências:

- [ ] Pré-tokenizadores BPE adicionais do llama.cpp (`default`, `deepseek-llm`, `deepseek-coder`, `falcon`, `starcoder`, `command-r`, `tekken`, etc.) e tipos não-GPT-2 de `tokenizer.ggml.model` (`hybriddna`, `whitespace`, `bert`/WPM, `t5`/UGM); hoje retornam `UnsupportedPreTokenizer`/`UnsupportedModel`.
- [ ] Testar `lobster inspect` e o tokenizer em outros modelos GGUF reais (Llama/Qwen com SPM/BPE) além do TinyLlama.

## Fase 2 — Core mínimo e CPU escalar F32/F16

**Status:** Concluída no escopo F32/F16 (paridade direta com llama.cpp validada com TinyLlama na Fase 3)

Entregas concluídas:

- [x] `lobster-core-tensor`:
  - `DType` (`F32`, `F16`) e `F16` próprio (binary16 com arredondamento round-to-nearest-even, subnormais, infinito e NaN), sem dependência externa;
  - `Shape` row-major com validação de overflow; `Tensor` contíguo F32/F16 com criação validada, acesso tipado, `to_f32`, `get_f32` e `reshape` sem cópia;
  - `TensorError` cobrindo overflow de dimensões, tamanho divergente, falha de alocação e tipo incompatível.
- [x] `lobster-core-backend`: trait `Backend` com `mat_vec`, `rms_norm`, `rope` (parametrizado por `RopeType`: `Normal` com pares consecutivos `(2i, 2i+1)`, usado pelo Llama do llama.cpp, e `Neox` com pares `(i, i + rope_dim/2)`), `attention` (GQA/MQA, softmax com subtração do máximo), `swiglu`, `add` e `embedding`; todas as operações recebem saída pré-alocada, validam antes de escrever, acumulam em `f32` e convertem para o tipo da saída. `BackendError` cobre rank, forma, parâmetro e tipo inválidos.
- [x] `lobster-core-cpu`: `CpuBackend` escalar de referência, com views `Slice`/`SliceMut` para F32/F16, validação centralizada e kernels em laços simples; 11 testes (6 de operações incluindo F16 e GQA, 5 de erros e preservação da saída).
- [x] `lobster-llm-models`:
  - `LlamaConfig::from_gguf` lendo `llama.embedding_length`, `block_count`, `attention.head_count`, `attention.head_count_kv` (padrão `head_count`), `feed_forward_length`, `context_length`, `layer_norm_rms_epsilon`, `rope.freq_base`, `rope.dimension_count` (padrão `head_dim`) e `n_vocab` de `token_embd.weight`; valida múltiplos, dimensões positivas, epsilon/theta finitos e `rope_dim` par;
  - `LlamaWeights` carregando `token_embd.weight`, `output_norm.weight`, `output.weight` opcional e todos os tensores `blk.N.*` em F32/F16, invertendo as dimensões GGUF (`ne[0]` primeiro) para row-major; erros para tensor ausente, forma incompatível, tipo quantizado e bytes inválidos;
  - `KvCache` em F32 com forma `[n_kv, capacity, head_dim]` por camada, `write`/`advance`/`reset`/`matches`, validação de capacidade;
  - `LlamaModel::forward` por token: embedding, RMSNorm da atenção, projeções Q/K/V, RoPE, escrita no cache, atenção GQA, projeção de saída e residual, RMSNorm/SwiGLU/FFN e residual, RMSNorm final e logits (com fallback de `output.weight` para `token_embd.weight`); tokens e capacidade validados antes de alterar o cache;
  - `ModelError` cobrindo GGUF, tensor, backend, metadados, configuração, tensores, token, contexto, prompt vazio e cache incompatível.
- [x] `lobster-llm-runtime`: `Runtime::open`/`from_gguf` com backend CPU instanciado via `Box<dyn Backend>`, `Session` com KV cache e logits próprios, `forward`, `greedy_next`, `generate_greedy` (greedy determinístico) e `RuntimeError`.
- [x] Testes: 51 novos (11 em `lobster-core-tensor`, 11 em `lobster-core-cpu`, 26 em `lobster-llm-models`, 3 em `lobster-llm-runtime`), total do workspace 120 aprovados + 2 opt-in. O forward de ponta a ponta usa um Llama sintético F32 e F16 (2 camadas, GQA, `n_vocab = 7`) comparado com uma implementação de referência independente em `tests/common/reference.rs`, além de equivalência entre prompt completo e passo a passo, fallback de `output.weight`, reset de cache e validações de erro.
- [x] `cargo fmt --check`, `clippy -D warnings`, `cargo test --workspace` e `cargo check --workspace --target aarch64-linux-android` aprovados localmente.

Pendências:

- [x] Comparar logits com o llama.cpp compilado: concluído na Fase 3 com o llama.cpp compilado localmente (MSVC 2022 + NMake); ver Fase 3.
- [x] Rodar o Llama sintético ou um modelo real em F32/F16 de ponta a ponta; o TinyLlama disponível é Q4_K_M e foi carregado/executado na Fase 3 (pesos quantizados).
- [ ] Otimizar o `KvCache`/workspace (evitar cópias e alocações por passo) quando a Fase 4 introduzir SIMD/threads.

## Fase 3 — Quantização Q8_0, Q4_0, Q4_K e Q6_K

**Status:** Concluída

Entregas concluídas:

- [x] `lobster-core-quant`:
  - `F16` movido de `lobster-core-tensor` para o core-quant (sem dependências) e re-exportado por `lobster-core-tensor`; os 5 testes de F16 foram movidos junto.
  - Layouts e constantes dos quatro formatos conforme o plano: Q8_0 (32 valores/34 bytes), Q4_0 (32/18), Q4_K (256/144) e Q6_K (256/210), portados de `ggml-common.h`/`ggml-quants.c` (llama.cpp, MIT).
  - `dequantize_block` (buffer fixo, sem alocação) e `dequantize_row` para cada formato; `quantize_row` de referência para gerar dados de teste (Q8_0/Q4_0 seguem o ggml; Q4_K/Q6_K são quantizadores escalares simplificados e documentados como não bit a bit idênticos ao llama.cpp).
  - `QuantError` para tamanhos inválidos de bytes/valores e saídas incompatíveis.
  - Testes: 5 de F16, 5 de vetores de referência (blocos sintéticos e valores esperados gerados por implementação independente em Python a partir do layout do ggml, conferidos exatamente) e 6 de ida/volta com tolerâncias por formato (Q8_0 1%, Q4_0 14%, Q4_K 15%, Q6_K 5% de erro máximo relativo), zeros, não finitos, constantes e erros.
- [x] `lobster-core-tensor`:
  - `DType` ganhou `Q8_0`, `Q4_0`, `Q4_K` e `Q6_K` com `is_quantized`, `block_values` e `block_bytes`.
  - `Tensor::from_quantized` valida tipo quantizado, elementos múltiplos do bloco e tamanho em bytes; `as_bytes`, `to_f32` (dequantiza) e `get_f32` (decodifica só o bloco do índice) para tensores quantizados; `TensorError` ganhou erros específicos.
  - 4 testes novos de criação, acesso, reshape e erros.
- [x] `lobster-core-backend` / `lobster-core-cpu`:
  - Contrato atualizado: `mat_vec` e `embedding` aceitam pesos quantizados; as demais operações exigem tensores densos e retornam `BackendError::UnsupportedDType` para quantizados.
  - Kernels `ops_quant.rs`: produto matriz-vetor e embedding decodificam cada bloco para um buffer fixo na pilha e acumulam em `f32`, sem expandir a matriz inteira para F32; saída F32 ou F16.
  - 5 testes novos comparando kernels quantizados ao caminho denso equivalente (F32 e F16) e validando erros de forma/tipo e preservação da saída.
- [x] `lobster-llm-models`:
  - `load_tensor` aceita F32, F16, Q8_0, Q4_0, Q4_K e Q6_K; tensores quantizados precisam ser matrizes com colunas múltiplas do bloco (novo erro `QuantizedTensorLayout`) e são armazenados em bytes, sem dequantização no carregamento; tipos não suportados (ex.: Q4_1/Q5_0) retornam `UnsupportedTensorType`.
  - Testes sintéticos com modelo Llama de 256 dimensões (1 camada, GQA 4/2) em cada formato quantizado e em formatos mistos (Q4_K + Q6_K), comparados a uma referência independente com os pesos decodificados (tolerância 1e-4), incluindo forward incremental e reset de cache.
  - Testes opt-in com o TinyLlama real: carregamento completo dos 201 tensores (135 Q4_K, 21 Q6_K e 45 F32) e verificação por hash FNV dos bits `f32` dos dois primeiros blocos de tensores Q4_K e Q6_K contra implementação independente em Python sobre os bytes do arquivo.
- [x] `lobster-llm-runtime`: testes opt-in em release com TinyLlama real (prompt "The capital of France is"):
  - `greedy_com_tinyllama_real`: logits finitos, `greedy_next` igual ao argmax, `generate_greedy` determinístico e sequência greedy de 8 tokens `[3681, 29889, 13, 13, 29906, 29889, 350, 29889]` (`"Paris.\n\n2. B."`), idêntica à do `llama-completion --temp 0` do llama.cpp (`" Paris.\r\n\r\n2. B."`);
  - `logits_batem_com_llamacpp`: compara os 32.000 logits do último token do prompt com o binário salvo pelo `llama-debug --save-logits` do llama.cpp (compilado localmente com MSVC 2022 + NMake em `target/llama-nmake`, sem GPU): `max_abs = 0.407`, `mean_abs = 0.068`, `rel_l2 = 0.0167`, `cosine = 0.99986`, top-1 idêntico (`3681`). Tolerância definida no teste: `rel_l2 < 0.02` e `cosine > 0.999`; a diferença residual vem da quantização das ativações em Q8_K e da acumulação SIMD/OpenMP do llama.cpp para pesos K-quant, enquanto o Lobster acumula em `f32` sobre blocos decodificados (o cache KV F32/F16 do llama.cpp não alterou os logits de referência).
  - Tempo escalar em release neste ambiente: ~46–68 s para ~32 tokens processados, sem SIMD/threads — otimização fica para a Fase 4.
- [x] Correção identificada pela paridade: o llama.cpp usa RoPE `NORMAL` (pares consecutivos `(2i, 2i+1)`) para `LLM_ARCH_LLAMA`, não `NEOX`; o backend passou a receber `RopeParams`/`RopeType`, o Llama usa `RopeType::Normal` e as referências dos testes foram atualizadas. Antes da correção, `rel_l2` era 0,265 e o top-1 divergia.
- [x] Gemma 4 passou a chamar `preload_linear_weights` na carga (`Gemma4Model::preload_weights` + `Model::preload`): no Gemma 4 E2B Q4_K_M (6 threads, 5 rodadas intercaladas), o primeiro prompt de 16 tokens foi de 2,054 s para 1,318 s (7,79 → 12,14 tok/s) e o de 64 tokens de 6,066 s para 5,295 s (10,55 → 12,09 tok/s); a carga passou de ~0,15 s para ~0,85 s (repack Q4_K serial de 1,11 GB) e o total até o primeiro token ficou praticamente igual (2,204 → 2,163 s; 6,218 → 6,143 s). Consulte [docs/q8-llama-gap.md](docs/q8-llama-gap.md).
- [x] Perfil por operação do Gemma 4 (`bench_gemma4` + perfil opt-in do modelo em `gemma4/profile.rs`, `LOBSTER_GEMMA4_PROFILE=1`/`gemma4_profile_enable`): no decode em contexto curto, `mat_vec` Q4_K ~49%, `mat_vec` F32 denso `inp_gate`/`proj` ~27% (escalar e serial), Q6_K ~10%, `per_layer_model_proj` F32 ~5%, GELU ~3%, atenção ~2%, RoPE ~1%, RMSNorm <1%, resto ~7–12%; em ctx 260 a atenção cresce para ~16%. Comparação intercalada com llama.cpp VNNI (Gemma 4 E2B Q4_K_M, 6 threads): prefill 16/64/512 = 10,34/10,04/9,31 tok/s contra 106,44/275,44/422,04; decode 64 = 10,42 (d16) e 7,80 (d512) tok/s contra 15,67 e 15,77. Consulte [docs/gemma4.md](docs/gemma4.md).
- [x] Otimizações do Gemma 4 no CPU: (1) prefill em lote (`forward_batch`, chunks de 64, `mat_mul` GEMM + `attention_batch_windowed`); (2) `mat_vec` denso F32/F16 AVX2+pool (`dense_vec.rs`, limiar 200k; `inp_gate`/`proj` ~392 → ~56–74 µs, PLE proj ~4,7 → ~2 ms); (3) atenção AVX2+paralela via novos métodos do contrato `Backend` (`attention_windowed`/`attention_batch_windowed`, fallback escalar padrão) e cache KV contíguo `[n_kv, capacity, head_dim]` (atenção ctx 260: ~18 → ~2,3 ms/token); (4) RoPE com frequências pré-computadas e seno/cosseno por posição (~1,2 → ~0,03 ms/token) e GELU AVX2 (~2,9 → ~0,3 ms/token); (5) normas como `Vec<f32>`, `LinearWorkspace`/`TokenScratch` reutilizáveis e `Tensor::into_f32` sem cópia. Resultado (3 rodadas intercaladas, 6 threads, llama.cpp VNNI): prefill 16/64/512 = 70,56/76,73/75,79 tok/s contra 101,52/261,15/428,24 (antes 10,34/10,04/9,31); decode 64 = 14,66 (d16) e 13,97 (d512) tok/s contra 15,24 e 14,23 (antes 10,42 e 7,80). Consulte [docs/gemma4.md](docs/gemma4.md).
- [x] Q4_K GEMM4 com AVX-VNNI e Q6_K 8×8 expandido: Q4_K `mat_mul` passou a usar `vpdpbusd` + escalas i32 por padrão (`LOBSTER_Q4_K_VNNI=0` força AVX2/FMA; lote 16 ~0,21–0,23 ms contra ~0,28 no AVX2, lote 4 ~0,058–0,061 contra ~0,071–0,075). Q6_K ganhou repack 8×8 expandido (`q6_k_8x8.rs`, 2192 bytes por bloco de 8 linhas × 256 colunas contra 1680 brutos, +30,5%), cache próprio com o mesmo orçamento único e GEMM4 AVX-VNNI/AVX2 (`LOBSTER_Q6_K_VNNI=0`, `LOBSTER_Q6_K_REPACK=0`); a cauda de lote é completada com GEMM4. O decode Q6_K permanece no kernel bruto porque o layout expandido perde em banda (24 chamadas/token: ~446–489 µs contra ~345–429 µs no bruto). No Gemma 4 E2B Q4_K_M (6 threads, afinidade 0x555, prioridade alta, 3 rodadas, 32% de carga de fundo): prefill 16/64/512 = 99,25/124,37/120,94 tok/s (antes 70,56/76,73/75,79) e decode 64 = 16,65 (d16) / 15,71 (d512) tok/s (antes 14,66/13,97), contra llama.cpp VNNI na mesma janela 172,99/413,33/565,08 e 16,61/16,02; repack Q6_K desligado no prompt 512 caiu de ~4,5 s para ~5,0 s (~10%), Q4_K VNNI desligado para ~4,8 s (~11%) e Q6_K VNNI desligado ~4,4 s contra ~4,3 s (~3%). `repack_stats` no Gemma: 206 pesos e 1325,6 MB (182 e 1062,3 MB sem Q6_K); último token greedy determinístico e igual entre os caminhos. Consulte [docs/gemma4.md](docs/gemma4.md).
- [x] Validação: `cargo fmt --check`, `clippy -D warnings`, `cargo test --workspace` (343 aprovados + 8 opt-in ignorados) e `cargo check --workspace --target aarch64-linux-android` aprovados localmente; o check Android mantém avisos de código morto/variável não usada em módulos de fallback (padrão já existente); testes opt-in do TinyLlama executados manualmente (2 em `lobster-llm-models` em debug, 3 em `lobster-llm-runtime` em release).

Pendências:

- [ ] Quantizadores Q4_K/Q6_K bit a bit compatíveis com o llama.cpp (hoje só a decodificação/inferência é compatível; os quantizadores de teste são simplificados).
- [ ] Otimização dos kernels quantizados (SIMD/threads) e uso de buffers alinhados/sem cópia do mmap — Fase 4.

## Fase 4 — CPU SIMD e multithread

**Status:** Parcial — AVX2/FMA/VNNI, multithread (pool próprio), prefill em lote, kernels bloqueados de 4 tokens, carga zero-copy, Q8_0 inteiro com repack 8×8/GEMM de 4 tokens, Q4_K/Q6_K com repack 8×8/VNNI e atenção/SwiGLU vetorizados concluídos e medidos; NEON e kernels Q4_0 pendentes

Entregas concluídas:

- [x] Harness de benchmark no CLI: `lobster bench <arquivo.gguf> [--prompt N] [--gen N] [--context N] [--threads N]`, medindo carga, prefill e decode separadamente (tokens/s), com padrões documentados e testes de parsing.
- [x] `CpuBackend` com `with_threads(n)` (pool próprio `SpinPool` persistente com espera ativa de 100 µs antes de dormir; `Default` = 1 thread), `BackendError::ThreadPoolFailed`, `Runtime::open_with_threads`/`from_gguf_with_threads` e `RuntimeError::Backend`. O Rayon foi removido de `lobster-core-cpu` (menos uma dependência); o pool propaga pânicos de workers/chamador, serializa execuções concorrentes e tem 4 testes unitários.
- [x] Carga zero-copy do mmap: `Tensor::from_quantized_shared` e `SharedBytes` (`core-tensor`: `storage.rs`/`quantized.rs`) guardam uma faixa do mmap sem copiar; `GgufFile` usa `Arc<Mmap>`, expõe `SharedSource`/`tensor_shared` e o carregador de pesos compartilha os bytes de todos os tensores quantizados (Q4_K/Q6_K do TinyLlama; normas F32 e tensores densos F16/F32 continuam copiados). Tempo de carga caiu de ~0,7–1,0 s para ~0,015–0,04 s e deixa de duplicar ~630 MB de pesos na RAM; em compensação, o primeiro prefill absorve os page faults do mmap (~0,59–0,62 s para 16 tokens, ~26–27 tok/s, contra ~0,16 s com pesos copiados), mas o tempo total até o primeiro token ainda cai (~0,61–0,66 s contra ~1,0–1,4 s). Em modo copiado, o prefill de 16 tokens ficou em ~31–34 tok/s sob a mesma carga de fundo; o decode ficou na mesma faixa (~16–22 tok/s com o emulador HD-Player consumindo CPU em segundo plano, contra ~29–30 tok/s em ambiente ocioso). Logits/greedy idênticos.
- [x] Paralelismo em `mat_vec` denso e quantizado (saída F32/F16): linhas distribuídas no pool quando `linhas * colunas >= 3_000_000`; limiar medido em `i5-13400F` (matriz 256×2048 perde ~70 µs com sincronização; 2048×2048 empata; 5632×2048 ganha ~2×).
- [x] Kernels AVX2/FMA para Q4_K × Q8_K e Q6_K × Q8_K, portados de `ggml-cpu/arch/x86/quants.c` (MIT), com quantização das ativações em Q8_K (`q8k.rs`, portada de `ggml-quants.c`) e dispatch em runtime (`is_x86_feature_detected!("avx2")` + `"fma"`). CPUs sem AVX2/FMA e formatos Q8_0/Q4_0 usam o caminho escalar F32 existente.
- [x] Prefill em lote: novos métodos no contrato `Backend` (`mat_mul`, `embedding_batch`, `rms_norm_batch`, `rope_batch`, `attention_batch`), kernels em lote no CPU (`ops_batch.rs`, `ops_quant_batch.rs`, `embedding_batch`), `KvCache::write_batch`/`advance_by`, `BatchWorkspace` e `LlamaModel::forward_batch` com atenção causal e chunks de `PREFILL_CHUNK = 64` tokens; `forward` com 1 token mantém o caminho incremental. `mat_mul` quantizado percorre as linhas do peso no laço externo e os tokens no interno (linha do peso em cache) e transpõe o resultado. Testes: 6 de operações em lote contra as versões por token, prefill multi-chunk (70 tokens) igual ao incremental e paridade/greedy do TinyLlama inalterados.
- [x] Kernels AVX2/FMA bloqueados de 4 tokens (`q4_k_group4.rs`, `q6_k_group4.rs`): decodificam escalas, mínimos, nibbles/6 bits e máscaras de escala do bloco de peso uma única vez e atendem 4 tokens Q8_K; tokens restantes usam o kernel de 1 token. Validados contra a referência inteira escalar (`1e-4`), com logits/greedy do TinyLlama idênticos.
- [x] Testes: 4 unitários em `lobster-core-cpu` (Q8_K e AVX2 contra referência inteira escalar `q8k_ref.rs`, tolerância 1e-4), testes de integração de `mat_vec`/embedding/erros/paralelo/RoPE, tolerâncias atualizadas para o caminho Q8_K (2% em `mat_vec`, 3% em logits sintéticos), paridade com llama.cpp mantida (top-1 e 8 tokens greedy idênticos; `rel_l2 = 0,0197`, `cosine = 0,9998`).
- [x] Benchmark registrado (Windows, Intel Core i5-13400F 10C/16T, `rustc` release padrão, TinyLlama Q4_K_M, contexto 64):

  | Configuração | Prefill (tok/s) | Decode (tok/s) |
  | --- | ---: | ---: |
  | Escalar, 1 thread (prompt 8/gen 4) | 0,44 | 0,44 |
  | Escalar, 8 threads (prompt 8/gen 4) | 2,53 | 2,28 |
  | AVX2/FMA + kernels 4× + SpinPool, 1 thread (mediana de 3) | 37,36 (34,2–40,5) | 13,96 (13,8–14,3) |
  | AVX2/FMA + kernels 4× + SpinPool, 2 threads (mediana de 3) | 71,79 (70,3–72,4) | 25,46 (25,4–25,7) |
  | AVX2/FMA + kernels 4× + SpinPool, 4 threads (mediana de 3) | 98,88 (93,7–102,2) | 29,73 (29,4–29,8) |
  | AVX2/FMA + kernels 4× + SpinPool, 6 threads (mediana de 3) | 109,96 (97,6–113,5) | 29,30 (28,7–29,7) |
  | AVX2/FMA + kernels 4× + SpinPool, 8 threads (mediana de 3) | 96,73 (96,6–101,7) | 29,07 (27,4–29,3) |
  | llama.cpp `b1-0fd7adf`, 4 threads (prompt 17/n 9) | ~119–130 | ~31,6–33,8 |
  | llama.cpp `b1-0fd7adf`, 8 threads (prompt 17/n 9) | ~140–169 | ~32,4–37,0 |

  Os números escalares foram medidos antes do SIMD (prompt 8/gen 4); os de AVX2 com prompt 16/gen 8 (3 execuções; houve variação de ~10–20% entre execuções neste ambiente, inclusive no llama.cpp, que roda junto com aplicativos de fundo do usuário). As linhas de AVX2/SpinPool foram medidas antes da carga zero-copy (pesos copiados) e com o ambiente mais ocioso; depois, com o emulador Android HD-Player consumindo ~2,4 núcleos em segundo plano, tanto o Lobster quanto o llama.cpp oscilaram bastante (o modo copiado caiu para ~31–34 tok/s de prefill e ~13–18 tok/s de decode). O llama.cpp foi compilado localmente com MSVC 2022 + NMake (AVX2/OpenMP, `-ngl 0`, `-t 4/8`, `--temp 0`, `-no-cnv`). Com o SpinPool o custo de sincronização caiu de ~70 µs para ~1–5 µs por chamada (microbenchmark: 256×2048 em 4 threads caiu de ~96 µs para ~25 µs; 2048×2048 de ~174 µs para ~71 µs). Em 4–6 threads o decode ficou em ~29,1–29,7 tok/s (~87–93% do llama.cpp em 4 threads) e o prefill em ~98,9–110,0 tok/s (~77–85% do llama.cpp em 4 threads); acima de 6 threads o ganho some (núcleos P/E e contenção da espera ativa). A diferença restante vem de repack/layouts intercalados e kernels de decode. Microbenchmarks: `mat_vec` Q4_K ~19–21 GB/s e Q6_K ~14 GB/s em 4 threads.
- [x] Q8_0 inteiro como padrão em `x86_64` com AVX2/FMA (`LOBSTER_Q8_0_INTEGER=0` volta ao F32): quantização de ativações em Q8_0 escalar e AVX2 (`q8_0_quant.rs`, blocos idênticos), produto inteiro por linha (`q8_0_kernel.rs`), repack 8×8 preparado em paralelo na carga (`q8_0_repack.rs`, `LOBSTER_Q8_0_REPACK=0` desliga) e GEMM 8 linhas × 4 tokens com AVX-VNNI (`vpdpbusd` em asm VEX, `LOBSTER_Q8_0_VNNI=0` desliga) e fallback AVX2/FMA (`q8_0_gemm4.rs`). O repack ocupa os mesmos bytes do peso original (~1,1 GB no TinyLlama Q8_0, medido: working set 1064 → 2116 MB e memória privada 14 → 1065 MB) e leva ~0,33–0,38 s na carga. Para limitar o custo em modelos grandes, Q4_K e Q8_0 compartilham um orçamento único de memória (`repack_budget.rs`; padrão: metade da RAM disponível via `GlobalMemoryStatusEx`/`/proc/meminfo`; `LOBSTER_REPACK_MAX_MB` sobrescreve, `LOBSTER_REPACK=0` desliga todos; decisão tudo-ou-nada na carga com bloqueio de repacks tardios); a carga guarda a decisão em `repack_stats()` (`bytes`/`limit`/`status`) e só imprime no stderr com `LOBSTER_REPACK_LOG=1`; o repack Q4_K também é paralelizado pelo pool (carga do Gemma 4 0,85 → 0,47 s; TinyLlama Q4_K_M 0,269 → 0,149 s); no Android/aarch64 o módulo não é compilado.
- [x] Atenção e SwiGLU vetorizados em AVX2/FMA (`simd_avx2/attention*.rs`, `math.rs`): `exp` polinomial (erro relativo ~2,5e-7), softmax e soma de `values` vetorizadas; atenção paralela por cabeças no pool acima de 100 mil produtos. Decode da atenção caiu de ~314 µs para ~40 µs por chamada (e ~23 µs com o pool no contexto 256); `attention_batch` de ~1,4 ms para ~65–90 µs; `swiglu` de ~19,8 µs para ~4–5 µs.
- [x] Pool: escalonamento guiado (chunks grandes no início, pequenos no fim), spin padrão de 2 ms (`LOBSTER_POOL_SPIN_US=0` desliga), 128 chunks por thread e teto de 512 grupos (`LOBSTER_POOL_CHUNKS`/`LOBSTER_POOL_CHUNK`).
- [x] Benchmark Q8_0 (TinyLlama 1.1B Q8_0, i5-13400F, 6 threads, prompt 32/geração 128/contexto 256, 5 rodadas intercaladas, 25/12/2026) com llama.cpp `0fd7adf` recompilado com **AVX-VNNI** (`system_info` confirma `AVX_VNNI = 1`; o build anterior sem VNNI dava 114,8 tok/s de prefill e foi descartado): Lobster 290,6 tok/s de prefill e 19,46 de decode contra 128,4 e 20,31 do llama.cpp `--repack 1` (prefill 2,26× mais rápido; decode dentro da variação; Lobster forçado em AVX2 sem VNNI: 186,2 de prefill). Em 4 threads: 245,1/20,53 contra 113,3/21,06. Em contexto 1024 (prompt 512/geração 64): 297,6/20,18 contra 130,2/19,68. Números absolutos variam entre janelas; consulte [docs/q8-llama-gap.md](docs/q8-llama-gap.md).
- [x] Validação: `cargo fmt --check`, `clippy -D warnings`, `cargo test --workspace` e `cargo check --workspace --target aarch64-linux-android` aprovados localmente; testes opt-in de paridade (`llamacpp_parity` com referência regerada com `-ctk f32 -ctv f32 -fa off -t 1`: `rel_l2 = 0,0206`, `cosine = 0,99979`, top-1 idêntico; o próprio llama.cpp varia 0,0195–0,0209 entre FA on/off e KV F32/F16 neste modelo, então o teste usa `rel_l2 < 0,03` e `cosine > 0,9995` com essa justificativa registrada; a precisão dos kernels fica nos testes unitários contra referências escalares, 1e-4 a 2e-5; `tinyllama` com os 8 tokens greedy idênticos ao llama.cpp).

Pendências:

- [ ] NEON (aarch64): não implementado nem executado neste ambiente (sem hardware ARM/qemu); o target Android compila com o fallback escalar. Validar em aparelho real na Fase 5.
- [x] Repack Q4_K 8×8 AVX2 na carga (layout `block_q4_Kx8` do llama.cpp), com kernels GEMV e GEMM de 4 tokens; cópia repackada ocupa os mesmos bytes do peso original (~455 MB no TinyLlama Q4_K_M).
- [x] Repack Q6_K 8×8 expandido (`q6_k_8x8.rs`/`q6_k_8x8_cache.rs`, 2192 bytes/bloco, +30,5%) com GEMM4 AVX-VNNI/AVX2 e cauda completada com GEMM4; usado só no prefill (decode fica no kernel bruto, medido mais rápido em banda). `LOBSTER_Q6_K_REPACK=0`/`LOBSTER_Q6_K_VNNI=0` para A/B; custo no Gemma 4: +24 pesos e ~263 MB no orçamento compartilhado com Q4_K/Q8_0.
- [x] Kernels AVX2 dedicados para Q8_0 (inteiro, repack 8×8, GEMM de 4 tokens e VNNI).
- [ ] Kernels AVX2 dedicados para Q4_0 (hoje usa `legacy_dot` F32; TinyLlama Q4_K_M não o usa).
- [ ] Benchmarks adicionais em hardware mais limitado (ARM/Android e outro desktop) e em ambiente ocioso (o emulador Android em segundo plano adiciona ~2,4 núcleos de carga e grande variância).

## Fase 5 — Android ARM64

**Status:** Adiada por decisão do usuário — permanece pendente; o foco segue para as pendências da Fase 4 e depois a Fase 6

Escopo:

- Testar em aparelho Android real; medir RAM, tempo de carga, aquecimento, consumo e núcleos grandes/pequenos.
- Validar JNI/ABI (`lobster-ffi`) somente quando a integração exigir.

## Fase 6 — Runtime e servidor

**Status:** Concluída no escopo inicial — runtime (sampling, streaming/cancelamento, templates, Qwen2 inicial), CLIs `generate`/`chat` e `lobster-server` OpenAI-compatible entregues; extensões listadas em Pendências

Entregas concluídas:

- [x] `lobster-llm-runtime::sampling`: `SamplingParams` (temperatura, top-k, top-p, min-p, penalidade de repetição, penalidades de frequência e presença, `repeat_last_n`, seed), `GenerationConfig` (limite de tokens + EOS opcional), `Sampler` com RNG determinístico xorshift64* (`rng.rs`) e `RuntimeError::InvalidSampling`. Greedy é o caso de temperatura 0 ou top-k 1; penalidade de repetição divide logits positivos e multiplica negativos; frequência/presença descontam por contagem/presença na janela recente (iteração determinística via `BTreeMap`); logits não finitos são ignorados.
- [x] `StopSequences` (`stop.rs`): sequências de parada (até 4) com retenção de sufixos que podem iniciar uma parada, corte exato antes da parada e `flush` do texto retido; usado no CLI e no servidor em modo streaming e não streaming.
- [x] `Runtime::generate(session, prompt, config, on_token)`: streaming por callback (`FnMut(u32) -> bool`), cancelamento quando o callback devolve `false`, parada em EOS (sem emitir o EOS) e cache avançado pelo prompt + tokens gerados, exceto o último quando a geração para. `generate_greedy` permanece compatível.
- [x] CLI `lobster generate <arquivo.gguf> --prompt TEXTO [--max N] [--context N] [--threads N] [--temp F] [--top-k N] [--top-p F] [--min-p F] [--repeat-penalty F] [--frequency-penalty F] [--presence-penalty F] [--repeat-last-n N] [--seed N] [--stop TEXTO]`: completion cru com tokenizer SPM/BPE do GGUF, impressão em streaming, EOS do tokenizer, stop sequences e validação de contexto; testado no TinyLlama Q4_K_M com greedy (`"Paris.\n\n2. B."`) e amostragem (`--temp 0.8 --seed 42`).
- [x] Templates de conversa (`lobster-llm-runtime::chat`): `Role`, `ChatMessage` (system/user/assistant), `ChatTemplate::from_gguf`/`from_jinja`/`render` reconhecendo `RoleTags` (tags `<|system|>`, `<|user|>`, `<|assistant|>` com EOS textual, usado pelo TinyLlama) e `ChatMl` (`<|im_start|>`/`<|im_end|>`, usado por Qwen); templates desconhecidos retornam `RuntimeError::UnsupportedChatTemplate` em vez de renderizar errado. O template do TinyLlama foi lido de `tokenizer.chat_template` do GGUF e renderiza `<|papel|>\nconteúdo</s>` + `<|assistant|>` com `add_generation_prompt`.
- [x] CLI `lobster chat <arquivo.gguf> [--system TEXTO] [--message TEXTO] [--max N] [--context N] [--threads N] [--temp ...]`: modo one-shot (`--message`) ou interativo via stdin (`/exit`, `/reset`), com histórico multturno, template do GGUF, EOS do tokenizer e streaming; argumentos de amostragem compartilhados com `generate` (`args.rs`). Testado no TinyLlama: `--system "You are a helpful assistant" --message "What is the capital of France?" --temp 0` → `"The capital of France is Paris."`.
- [x] `lobster-server` (novo crate + binário): servidor HTTP/1.1 mínimo com `std::net::TcpListener` (uma thread por conexão, sem tokio/axum) e `serde_json`; `Backend` passou a exigir `Send + Sync` para compartilhar `Runtime` entre conexões. Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` e `POST /v1/completions`, com JSON e SSE streaming (`data: ...`, `data: [DONE]`), cancelamento quando a escrita SSE falha (cliente desconectou), `finish_reason` (`stop`/`length`), `usage`, tratamento de erros no formato OpenAI (400/404/405/500) e CORS/OPTIONS. Aceita `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`/`repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`, `max_tokens`/`max_completion_tokens`, `stream` e `stop` (string ou array de até 4). Cada requisição cria sua própria sessão; um modelo por processo. Testado manualmente no TinyLlama: `/v1/models`, chat não-stream (`"\nThe capital of France is Paris."`), completion (`"Paris.\nThe capital of France is"`), chat streaming com chunks SSE + `[DONE]` e stop `["."]` retornando `"Paris"` com `finish_reason = "stop"` (JSON e SSE).
- [x] Suporte inicial a Qwen2: `Architecture::{Llama, Qwen2}` na configuração (metadados `qwen2.*`, `key_length`/`value_length`, `rope.freq_base` padrão 1e6, RoPE `Neox`, `has_qkv_bias`); carregamento de vieses opcionais `attn_q.bias`/`attn_k.bias`/`attn_v.bias`; nova operação de backend `add_bias_in_place` (rank 1/2, F32/F16, validada e testada); forward incremental e prefill em lote aplicam viés e usam `config.rope_type()`. Testes com Qwen2 sintético (`tests/qwen.rs` + `tests/common/qwen.rs`): logits batem com forward de referência independente (RoPE Neox + vieses) e lote equivale ao incremental. Tokenizer `qwen2` (BPE) e template `ChatMl` já estavam prontos; validação com um GGUF Qwen2 real fica como próximo teste recomendado.
- [x] Testes: 7 unitários de amostragem/stop (`sampling_tests.rs`, `stop_tests.rs`), 3 de integração do runtime (greedy equivalente, cancelamento/EOS, amostragem determinística e parâmetros inválidos), 3 unitários de template (`chat_tests.rs`), 2 unitários e 2 de integração do CLI `generate`, 2 unitários (`chat_tests.rs` do CLI) e 2 de integração do CLI `chat`, 3 de parsing HTTP (`http_tests.rs`), 3 de validação da API (`params_tests.rs`), 1 de `add_bias_in_place` em `ops.rs` + rejeições em `quant_errors.rs`, 2 de configuração Qwen2 (`config.rs`) e 2 de forward Qwen2 (`qwen.rs`). Total do workspace: 205 aprovados + 6 opt-in ignorados.

Pendências (extensões após o escopo inicial):

- [ ] Validação com um GGUF Qwen2/Qwen2.5 real (ex.: Qwen2.5-0.5B-Instruct Q4_K_M) em CLI, servidor e paridade numérica; hoje o Qwen2 está validado com modelo sintético + forward de referência.
- [ ] Sampling adicional: `logprobs`/`top_logprobs` (exigem expor log-probabilidades por passo), beam search opcional.
- [ ] Servidor: autenticação/chaves de API (hoje sem auth, bind padrão 127.0.0.1), limite de concorrência/fila, `stream_options.include_usage`, `n > 1` e teste e2e automatizado (hoje validação manual no TinyLlama).
- [ ] Templates Jinja arbitrários: hoje só `RoleTags` (TinyLlama) e `ChatMl` (Qwen) são reconhecidos; templates fora desses padrões retornam `UnsupportedChatTemplate` (avaliar `minijinja` ou subconjunto maior quando necessário).
- [ ] Cache incremental entre turnos no `chat`/servidor (hoje cada turno re-renderiza o histórico e reinicia a sessão).

## Fase 7 — Backends GPU (Vulkan e WGPU)

**Status:** Concluída no escopo inicial, com integração opcional no runtime/CLI/servidor, cache LRU de pesos, memória `DEVICE_LOCAL` no Vulkan, pool de buffers temporários/staging, upload de pesos em pipeline, shader quantizado vetorizado, plano de execução residente (um submit por forward) e KV cache persistente na GPU nos dois backends, além de pré-carga em lote de pesos; benchmarks de produto e de inferência completa registrados. O Vulkan supera o CPU e fica na faixa do llama.cpp Vulkan em estado estacionário no TinyLlama; o WGPU também supera o CPU no decode.

Escopo entregue (decisão do usuário: a Fase 7 inclui os dois crates GPU):

- `lobster-core-vulkan`: Vulkan 1.0 direto via `ash`; `build.rs` traduz os 13 shaders WGSL (incluindo variantes especializadas Q4_K e Q6_K) para SPIR-V 1.0 com `naga` (Rust puro, apenas em build-dependency) e os embute no binário. O runtime cria pipelines a partir do SPIR-V embutido, sem compilador externo. Buffers de trabalho e pesos ficam em memória `DEVICE_LOCAL` (com fallback host-visível quando o dispositivo não oferece esse tipo); uploads e readbacks usam buffers de staging host-visíveis com cópias e barreiras explícitas.
- `lobster-core-wgpu`: `wgpu 27` (`std`, `vulkan`, `dx12`, `wgsl`) com cópias independentes dos 14 shaders WGSL (11 originais + `kv_append` + variantes Q4_K/Q6_K); o próprio WGPU compila os pipelines. Seleciona Vulkan ou DX12, prefere GPU discreta e não solicita features opcionais.
- Contrato compartilhado: mesma layout de bindings (0 = parâmetros, 1..4 = tensores), mesmas operações (`mat_vec`, `mat_mul`, `rms_norm`, `rope`, `swiglu`, `add`, `add_bias_in_place`, `embedding`, `attention`) e o mesmo contrato de parâmetros/limites. Pesos quantizados `Q8_0`/`Q4_0`/`Q4_K`/`Q6_K` são enviados crus e decodificados no shader, bloco a bloco.
- Cache persistente de pesos por backend (LRU com orçamento padrão de 1 GiB, configurável por `new_with_weight_budget`), indexado por `Tensor::content_id()`. Acertos não reenviam o peso; métricas expõem `weight_cache_hits`, `weight_cache_misses`, `weight_cache_evictions` e `weight_cache_bytes`. `reset_metrics` zera contadores mas preserva os bytes em cache.
- Execução síncrona por operação: upload dos operandos, gravação/submissão do comando de computação e cópia de saída, espera do dispositivo e download via readback. Métricas expõem `upload_bytes`, `download_bytes`, `dispatches`, tempos por fase (`upload_ns`, `dispatch_ns`, `download_ns`, `total_ns`), buffers alocados e pico de bytes vivos.
- Validação de formas, ranks, dtypes, tokens, limites do dispositivo (`max_storage_buffer_binding_size`, `max_buffer_size`, grupos de trabalho por eixo) e amostragem causal de atenção antes de despachar; erros retornam `BackendError::ExecutionFailed` com `op` do backend.
- Integração opcional no runtime: `BackendKind::{Cpu, Vulkan, Wgpu}` (CPU padrão), `Runtime::open_with_backend`/`from_gguf_with_backend`; CLI (`bench`, `generate`, `chat`) e servidor aceitam `--backend cpu|vulkan|wgpu`. A camada de modelos continua sem instanciar backends concretos.
- Testes de integração espelham os do Vulkan (densos, quantizados, atenção e validação) comparando com o CPU; quando não há adaptador, `WgpuError::Unavailable`/`VulkanError::Unavailable` permite pular o teste explicitamente.
- Correção do travamento no driver AMD (RX 7600): com buffers de trabalho host-visíveis, um único despacho Q6_K de `ffn_down` levava ~2,8 s (acima do timeout TDR do Windows, ~2 s) e o `queue_submit` seguinte falhava com `ERROR_DEVICE_LOST`. Os temporários e pesos passaram a residir em `DEVICE_LOCAL` com transferência por staging; o mesmo modelo completo passa a concluir prefill e decode sem perda de dispositivo.
- Pool de buffers: ambos os backends reutilizam o menor buffer temporário livre que comporte o tamanho pedido (limite de 64 MiB; o WGPU também casa `BufferUsages`) e o Vulkan reutiliza buffers de staging host-visíveis com mapeamento persistente. O benchmark de produto passou a registrar 0 buffers alocados por operação e 100% de acerto de cache em estado aquecido, reduzindo operações pequenas de ~4–6 ms para ~0,1–0,3 ms no Vulkan.
- Shader quantizado (`mat_mul_quant.wgsl` nos dois backends): o trabalho é dividido em chunks de 32 valores (um bloco Q8_0/Q4_0, 1/8 de bloco Q4_K/Q6_K); cada thread consome chunks com passo 64 e o grupo reduz no final. Pesos são lidos em palavras de 32 bits (com leitura little-endian segura para blocos desalinhados) e a entrada em `vec4<f32>`; Q4_K/Q6_K mantêm o mapeamento de escalas/mínimos do formato. O prefill de `mat_mul` quantizado deixou de usar 1 thread por bloco de 256 valores.
- Upload Vulkan de pesos grandes: dividido em blocos de 4 MiB com dois stagings, dois command buffers e duas fences alternadas, sobrepondo escrita do host e cópia para o dispositivo; `wait_fence` consulta o status em espera ativa curta antes de recorrer à espera bloqueante.
- Plano de execução residente (`DevicePlan` em `lobster-core-backend`, implementado no Vulkan): o modelo registra todas as operações de um token/lote usando tensores que ficam na GPU; o Vulkan grava uploads, barreiras, despachos, cópias de KV cache e readbacks em um único command buffer e espera um único fence. Ativações e KV cache não fazem mais round-trip host por operação; apenas logits e os K/V novos voltam ao host. O plano mantém o backend exclusivo enquanto existe e é destruído ao final do forward.
- Pré-carga de pesos (`Backend::preload_weights` + `LlamaModel::preload_weights` chamado no `Runtime::from_gguf_with_backend`): o Vulkan envia os pesos em blocos de 16 MiB com dois stagings/fences alternados, deduplicando por `content_id`; isso move o custo de transferência para a carga do modelo e deixa o primeiro prefill rápido.
- KV cache persistente no Vulkan: `DevicePlan::attach_kv_cache` mantém os buffers de K/V de cada camada no dispositivo entre forwards, indexados por `KvCache::device_id()`; só há upload na primeira utilização (e não há upload inicial quando o cache começa vazio). Os K/V novos continuam sendo copiados para o host para manter o `KvCache` consistente, mas o cache inteiro não é mais reenviado a cada token. O decode subiu de ~39 para ~102 tok/s e o prefill para ~115 tok/s no TinyLlama (RX 7600).
- Plano residente e KV cache persistente no WGPU: o mesmo `DevicePlan` foi implementado sobre um único `CommandEncoder`/submit, com bind groups por despacho, parâmetros em buffer alinhado, readback único e buffers persistentes de K/V por sessão/camada; a pré-carga de pesos usa `write_buffer` + `poll` na carga. O KV append passou a usar o shader `kv_append.wgsl` dentro do mesmo passe de computação, eliminando as cópias que quebravam o passe por camada. O WGPU passou de ~7,2/5,9 para ~153/66 tok/s (prefill/decode), superando o CPU nos dois; os bind groups do plano são cacheados entre forwards, invalidados quando um buffer é destruído, e o runtime faz um forward mínimo na carga para acionar pipelines/buffers antes do primeiro prefill.

Benchmark de produto registrado (`examples/bench_product_{vulkan,wgpu}.rs`, 1024×1024, lote 4, 20 iterações, mediana de 3 execuções, ms/operação em cache aquecido — cada caso faz um aquecimento que popula o cache e mede `hit% = 100%`; a primeira chamada fria fica entre ~2–12 ms no WGPU e ~4–21 ms no Vulkan; Windows 11 build 26300, i5-13400F, 64 GB RAM, AMD Radeon RX 7600 driver 32.0.32031.5009 / LLPC 26.12.1, rustc 1.99.1 release):

| Caso | Vulkan wall | WGPU wall | CPU wall |
| --- | ---: | ---: | ---: |
| dense F32 `mat_vec` | 0,102 | 0,444 | 1,647 |
| dense F32 `mat_mul` (4) | 0,204 | 0,402 | 6,433 |
| Q8_0 `mat_vec` | 0,123 | 0,287 | 1,739 |
| Q8_0 `mat_mul` (4) | 0,212 | 0,574 | 6,634 |
| Q4_0 `mat_vec` | 0,147 | 0,605 | 2,031 |
| Q4_0 `mat_mul` (4) | 0,203 | 0,444 | 8,346 |
| Q4_K `mat_vec` | 0,143 | 0,384 | 0,124 |
| Q4_K `mat_mul` (4) | 0,226 | 0,316 | 0,389 |
| Q6_K `mat_vec` | 0,155 | 0,260 | 0,131 |
| Q6_K `mat_mul` (4) | 0,203 | 0,421 | 0,430 |

Os valores de CPU wall são os registrados antes da otimização (backend CPU inalterado); a nova coleta de Vulkan/WGPU manteve `bufs/op = 0`, `hit% = 100%` e pico de ~8–60 KiB em todos os casos.

Benchmark de inferência completa (TinyLlama 1.1B Chat Q4_K_M, contexto 128, prompt 16, decode 8, mediana de 3 execuções; mesmo hardware; `--backend` do CLI release):

| Backend | Carga (s) | Prefill (tok/s) | Decode (tok/s) | Último token |
| --- | ---: | ---: | ---: | ---: |
| CPU (4 threads) | 0,018 | 75,52 | 32,69 | 29958 |
| Vulkan | 0,901 | 105,07 | 79,96 | 29958 |
| WGPU (Vulkan do driver) | 1,526 | 153,10 | 66,36 | 29958 |

Leitura: os três backends produzem o mesmo último token greedy no TinyLlama real. Com plano residente, pré-carga em lote, KV cache persistente e shaders Q4_K/Q6_K especializados, o Vulkan mede ~105/80 tok/s (prefill/decode) e o WGPU ~153,1/66,4 tok/s (com cache de bind groups e warmup na carga) contra ~75/33 tok/s do CPU em 4 threads nesta coleta (o CPU melhorou com caminhos F32 diretos, RoPE, Q8_K e F16 inline); houve variação entre execuções (o Vulkan já mediu ~115/102 e ~105/78 em coletas anteriores, dependendo da carga do ambiente). A carga do Vulkan (~0,90 s) e a do WGPU (~1,53 s, incluindo o warmup de pipelines) incluem a leitura/page faults do mmap e o envio dos ~0,62 GB de pesos. No llama.cpp local com Vulkan (mesmo modelo/RX 7600), a janela curta de 8 passos mede ~9 tok/s por causa do warmup de compilação de pipelines, enquanto gerações longas ficam em ~72–80 tok/s de média (~100+ tok/s em estado estacionário); o Lobster pré-compila os shaders e fica na mesma faixa de estado estacionário no Vulkan. O WGPU selecionou o backend Vulkan do driver AMD no RX 7600.

Pendências:

- [x] Integrar um backend GPU como opção no runtime/CLI/servidor atrás de flag explícita, mantendo o CPU como padrão e fallback.
- [x] Reutilizar pesos entre tokens/camadas com cache LRU por `content_id()` e medir o efeito (benchmark em cache aquecido acima).
- [x] Pool/reuso de buffers temporários e staging nos dois backends, upload Vulkan em pipeline e shader quantizado com chunks de 32 valores e leituras de 32 bits; benchmarks atualizados acima.
- [x] Plano residente no Vulkan (`DevicePlan`, um submit por forward), pré-carga em lote de pesos e KV cache persistente na GPU; Vulkan passou a superar o CPU e a ficar na faixa do llama.cpp Vulkan em estado estacionário no TinyLlama.
- [x] Plano residente e KV cache persistente no WGPU; WGPU supera o CPU no decode.
- [ ] Validar em outra GPU/driver e em hardware limitado (incluindo adaptadores integrados/CPU do WGPU).
- [x] Shaders Q4_K/Q6_K especializados nos dois backends e otimizações pontuais no CPU (RoPE e `mat_vec` paralelo F32).
- [ ] Especialização completa dos shaders quantizados (incluindo kernels de atenção), redução de barreiras/bind groups e otimização do CPU (repack/layouts e mais paralelismo) somente após novo perfilamento.

## Fase 11 — MoE e multi-shard (Qwen4 35B-A3B)

**Status:** Parcial — o `qwen4exp` roda no GGUF real de dois shards em CPU,
com paridade de logits próxima e desempenho medido contra o llama.cpp;
template de raciocínio, prefill em lote e kernels vetorizados ficam pendentes.
Plano, decisões e números: [docs/qwen4-moe.md](docs/qwen4-moe.md).

- [x] `GgufSet` em `lobster-llm-gguf`: abre o primeiro shard, valida
  `split.no`/`split.count` e indexa os tensores de todos os shards.
- [x] IQ4_XS e IQ4_NL de referência em `lobster-core-quant`, mais Q5_K no
  carregador.
- [x] MoE com roteador, especialista compartilhado e pilhas quantizadas;
  hyper-connections; delta net; QSA com indexador; PLE por n-grama com a
  tabela IQ4_NL do shard 2; IMRoPE por seções.
- [x] Runtime/CLI: `Architecture::Qwen4`, `Model::Qwen4`/`Cache::Qwen4`,
  `Runtime::open*` por `GgufSet`, tokenizer `qwen4`/`qwen35` com
  `ignore_merges`; `inspect`, `bench`, `generate`, `chat` e servidor aceitam o
  primeiro shard.
- [x] Paridade: primeiro token greedy igual ao llama.cpp em 5 de 5 prompts;
  em 15 posições de um texto real, 14 com o mesmo top-1 e todas com o mesmo
  top-4.
- [x] Benchmark comparado (i5-13400F, 4 threads fixados, CPU): prefill 16
  ~3,9 tok/s e decode ~4,6 tok/s contra 21,8/7,4 do llama.cpp. A MoE caiu de
  ~163 para ~72 ms/token com o compartilhado fora do grupo misto, os `down`
  agrupados (`mat_vec_many`) e o spin adaptativo do pool.
- [ ] Template Qwen4 com bloco de raciocínio e ferramentas (hoje o `chat` usa
  o fallback ChatML).
- [ ] Prefill em lote com atenções vetorizadas, kernels Q5_K/IQ4_XS
  vetorizados e cache de especialistas.

## Decisões registradas

- **2026-12-24 — Fase 7 (GPU):** decisão do usuário inclui `lobster-core-vulkan` e `lobster-core-wgpu`. Vulkan usa `ash` em runtime e `naga` só em `build-dependencies` (WGSL → SPIR-V 1.0 embutido); WGPU usa `wgpu 27` com os mesmos shaders WGSL em cópias independentes. Ambos são síncronos por operação e validam limites do dispositivo; CPU continua fallback obrigatório e padrão.
- **2026-12-24 — Integração GPU no runtime/CLI:** `BackendKind::{Cpu, Vulkan, Wgpu}` vive em `lobster-llm-runtime::backend`; o runtime é o único ponto que instancia backends concretos (CPU com `threads`; GPU ignora `threads`). CLI (`bench`/`generate`/`chat`) e servidor expõem `--backend`; modelos continuam recebendo `&dyn Backend`.
- **2026-12-24 — Cache de pesos GPU:** cada backend mantém LRU persistente por `Tensor::content_id()` (novo ID a cada construção ou mutação via `as_f32_mut`/`as_f16_mut`; `reshape`/`clone` preservam). Orçamento padrão de 1 GiB, configurável; entradas usadas na operação atual são protegidas durante a inserção. Entradas antigas de tensores mutados ficam até a evicção LRU, limitadas pelo orçamento. `upload_bytes` conta apenas misses; `reset_metrics` preserva `weight_cache_bytes`.
- **2026-12-24 — Memória Vulkan e TDR AMD:** temporários e pesos Vulkan são alocados em `DEVICE_LOCAL` com fallback host-visível; transferências usam staging host-visível, cópias explícitas e barreiras (`TRANSFER_WRITE` → `SHADER_READ`/`SHADER_WRITE` e `SHADER_WRITE` → `TRANSFER_READ`). A mudança corrigiu o `ERROR_DEVICE_LOST` no RX 7600: antes, um despacho Q6_K sobre buffers host-visíveis levava ~2,8 s e estourava o TDR do Windows (~2 s). WGPU mantém buffers temporários gerenciados pelo próprio WGPU (`STORAGE | COPY_DST`, readback `MAP_READ`).
- **2026-12-25 - Shaders especializados e CPU:** foram adicionados shaders `mat_mul_q4_k.wgsl` e `mat_mul_q6_k.wgsl` nos dois backends (sem ramo de `dtype`; Q4_K usa leituras alinhadas de 32 bits). No CPU, o `rope_apply` passou a calcular `powf`/`sin_cos` uma vez por par (não por cabeça), o `mat_vec` paralelo F32 grava direto na saída, sem vetor temporário/cópia, e a quantização Q8_K arredonda com conversão direta para inteiro em vez de `round_ties_even()` por elemento, e a conversão `F16::to_f32`/`read_f16` foi marcada `#[inline]` para ser embutida nos kernels AVX2 (chamada milhões de vezes por token). O ganho de prefill no Vulkan foi de ~97 para ~105 tok/s na comparação A/B; o decode variou com a carga do ambiente (~78–102 tok/s).
- **2026-12-25 - WGPU residente:** o `DevicePlan` também foi implementado no WGPU (um `CommandEncoder`/submit, bind groups por despacho, parâmetros em buffer alinhado a 256 bytes, readback único, KV cache persistente e pré-carga com `write_buffer` + `poll`). Com o shader `kv_append.wgsl`, cache de bind groups e warmup na carga, o WGPU ficou em ~153/66 tok/s (prefill/decode) contra ~7/6 antes; o custo inicial de pipelines saiu do primeiro prefill e passou para `carga_s` (~1,53 s).
- **2026-12-25 - KV cache persistente:** `KvCache` ganhou um identificador estável (`device_id`) e o `DevicePlan` expõe `attach_kv_cache`; o Vulkan mantém os buffers de K/V por sessão/camada no dispositivo e só envia o cache inicial quando necessário. No TinyLlama, decode passou de ~39 para ~102 tok/s e prefill de ~69 para ~115 tok/s. Os caches persistentes têm orçamento LRU de 512 MiB por backend: ao ultrapassar o limite, o cache menos usado (exceto o da sessão atual) é destruído e, se a sessão voltar a usá-lo, é recriado a partir do host cache.
- **2026-12-25 - Plano residente e pré-carga:** `Backend::begin_device_plan` retorna um `DevicePlan` opcional; o modelo usa esse caminho quando disponível (Vulkan) e mantém o caminho síncrono como fallback (CPU/WGPU). O plano Vulkan registra operações em host, resolve pesos no cache e grava uploads, despachos, KV append, cópias e readbacks em um único command buffer/fence; `Backend::preload_weights` envia os pesos em lote na carga. No TinyLlama Q4_K_M (RX 7600), Vulkan ficou em ~69/39 tok/s contra ~30/16 tok/s do CPU (4 threads), com o mesmo último token greedy; a carga do Vulkan inclui a transferência dos pesos (~1,06 s).
- **2026-12-25 - CPU prefill: Q4_K VNNI e Q6_K 8×8:** o GEMM4 Q4_K usa AVX-VNNI por padrão (`vpdpbusd` + `mullo_epi32` para escalas i32; fallback AVX2/FMA, `LOBSTER_Q4_K_VNNI=0`), e o Q6_K ganhou um repack 8×8 expandido próprio (2192 bytes/bloco contra 1680, +30,5%) com cache no mesmo orçamento e GEMM4 AVX-VNNI/AVX2 (`LOBSTER_Q6_K_REPACK=0`, `LOBSTER_Q6_K_VNNI=0`), compartilhando o dispatch de `ops_quant_batch` via trait `RepackedWeight`; a cauda de 1–3 tokens é completada com GEMM4. O decode continua usando Q4_K repackado e Q6_K bruto porque o bloco expandido de Q6_K perde em banda para um token (24 chamadas/token: ~446–489 µs com repack contra ~345–429 µs no bruto). No Gemma 4 E2B Q4_K_M (6 threads, afinidade `0x555`, prioridade alta, 3 rodadas, ~32% de carga de fundo): prefill 16/64/512 = 99,25/124,37/120,94 tok/s (antes 70,56/76,73/75,79) e decode 64 = 16,65 (d16) / 15,71 (d512) tok/s (antes 14,66/13,97); llama.cpp VNNI na mesma janela ficou em 172,99/413,33/565,08 e 16,61/16,02 (a comparação é aproximada porque as ferramentas usam tokens sintéticos distintos). No prompt 512, desligar só o repack Q6_K piorou o prefill de ~4,5 s para ~5,0 s (~10%), Q4_K VNNI de ~4,3 s para ~4,8 s (~11%) e Q6_K VNNI de ~4,3 s para ~4,4 s (~3%). O `repack_stats` do Gemma passou a 206 pesos/1325,6 MB (182/1062,3 MB sem Q6_K); o último token greedy permaneceu igual entre os caminhos. Testes novos: GEMM4 Q6_K VNNI/AVX2/escalar contra `q8k_ref` (1e-4), layout/roundtrip/paralelo do repack Q6_K, integração com orçamento único/preload e paridade `mat_mul`×`mat_vec`.
- **2026-12-24 - Pool, upload e shader quantizado:** temporários e staging são reutilizados do pool (menor buffer que comporte, limite de 64 MiB; WGPU também casa `BufferUsages`), reduzindo o produto aquecido de ~4–6 ms para ~0,1–0,6 ms/operação e zerando alocações por operação. O Vulkan mantém o staging mapeado e envia pesos grandes em blocos de 4 MiB com dois stagings/fences; o `mat_mul_quant.wgsl` dos dois backends passou a usar chunks de 32 valores com leituras de 32 bits e `vec4<f32>`. Medição completa registrada acima nesta fase.
- **2026-12-24 — Formato do workspace:** edition 2024, `rust-version = "1.85"`, `publish = false`; licença ainda não definida.
- **2026-12-24 — `memmap2`:** dependência do `lobster-llm-gguf` para mmap somente-leitura. É Rust puro (sem compilar C/C++) e usa apenas APIs do sistema operacional.
- **2026-12-24 — `tempfile`:** dependência apenas de desenvolvimento para fixtures de teste; não entra no motor.
- **2026-12-24 — GGUF v1:** rejeitado, acompanhando o llama.cpp atual; apenas versões 2 e 3 são aceitas.
- **2026-12-24 — Strings GGUF:** exigidas como UTF-8 válido, conforme a especificação; strings inválidas retornam erro.
- **2026-12-24 — Alinhamento de tensores:** cada offset de tensor precisa ser múltiplo de `general.alignment`; offsets fora da seção de dados são rejeitados.
- **2026-12-24 — Dependência do CLI:** `lobster-cli` depende diretamente de `lobster-llm-gguf` para o `inspect`; passará a consumir `lobster-llm-runtime` quando ele existir.
- **2026-12-24 — Código de estudo:** `vendor/ggml` é apenas referência (clone raso do ggml v1.3.0), ignorado pelo Git e fora do workspace.
- **2026-12-24 — BPE GPT-2:** implementado com pré-tokenizadores `gpt-2`/`llama3`/`qwen2` portados dos splits em C++ (sem o DSL de regex completo); `unicode-general-category` (Rust puro) fornece `\p{L}`/`\p{N}`. Pré-tokenizadores fora dessas famílias retornam `UnsupportedPreTokenizer`.
- **2026-12-24 — Fixtures do tokenizer:** vetores `.inp`/`.out` do llama.cpp (licença MIT) copiados para `crates/lobster-llm-tokenizer/tests/fixtures/llama-spm/` com `LICENSE-llama.cpp` e `README.md` indicando o commit de origem.
- **2026-12-24 — `vendor/llama.cpp`:** clone raso (commit `0fd7adf8e96a15903f4d77e452b23c9eddfe1151`) usado apenas como referência de algoritmo e fonte das fixtures; não é dependência do Lobster. Para a paridade da Fase 3 foi compilado localmente fora do workspace (`target/llama-nmake`) com MSVC 2022 Community (`cl` 19.44) + NMake e Windows SDK 10.0.26100, usando `llama-debug` e `llama-completion` como referência. A tentativa de usar WSL foi bloqueada pela política de comandos do ambiente; o MSVC local atendeu à validação.
- **2026-12-24 — F16 próprio:** `F16` implementado em `lobster-core-tensor` (binary16 com round-to-nearest-even, subnormais, infinito e NaN), sem crate externa; validado com teste exaustivo de ida e volta nos 65536 padrões de bits.
- **2026-12-24 — Layout dos tensores:** o Core usa row-major com a dimensão mais significativa primeiro; as dimensões GGUF (`ne[0]` primeiro) são invertidas no carregamento dos pesos.
- **2026-12-24 — Contrato de backend:** operações recebem saída pré-alocada, validam formas/parâmetros antes de escrever, acumulam em `f32` e convertem para o tipo da saída; atenção suporta GQA/MQA exigindo `n_heads % n_kv == 0`.
- **2026-12-24 — KV cache:** armazenado em F32 com forma `[n_kv, capacity, head_dim]` por camada; valores F16 são convertidos na escrita, a capacidade é fixa e `reset` apenas zera `len`.
- **2026-12-24 — Forward Llama:** um token por passo com cache; tokens e capacidade são validados antes de qualquer alteração; `output.weight` é opcional e cai para `token_embd.weight`; o modelo não instancia backend (recebe `&dyn Backend`), e o runtime é quem escolhe o backend concreto.
- **2026-12-24 — RoPE do Llama:** o llama.cpp usa `LLAMA_ROPE_TYPE_NORM` para `LLM_ARCH_LLAMA` (pares consecutivos `(2i, 2i+1)`); o backend expõe `RopeType::{Normal, Neox}` via `RopeParams` e o Llama usa `Normal`. A hipótese inicial de Neox na Fase 2 foi corrigida pela comparação direta com o llama.cpp.
- **2026-12-24 — Tolerância de paridade com llama.cpp:** `rel_l2 < 0.02` e `cosine > 0.999` para os logits do TinyLlama, além de top-1 e sequência greedy idênticos. Na Fase 3 (escalar) a diferença foi ~1,7% rel L2; com o caminho AVX2/Q8_K da Fase 4 ficou em 1,97% rel L2 e `cosine = 0,9998`, mantendo top-1 e greedy idênticos. A diferença residual vem de acumulação/quantização de ativações em Q8_K e de SIMD/OpenMP do llama.cpp.
- **2026-12-24 — Pool próprio (`SpinPool`):** o Rayon foi removido de `lobster-core-cpu`; o pool persistente com workers que giram 100 µs antes de dormir reduziu a sincronização de ~70 µs para ~1–5 µs por chamada e melhorou decode/prefill em ~10–15%. `execute` serializa chamadas concorrentes, propaga pânicos e só retorna após todos os workers terminarem; cada worker escreve em faixas disjuntas via `SharedPtr` (com comentários de segurança).
- **2026-12-24 — Q8_K nas ativações:** com AVX2+FMA, Q4_K/Q6_K quantizam o vetor de ativação em Q8_K (como o llama.cpp) e multiplicam em inteiro; CPUs sem AVX2 e os formatos Q8_0/Q4_0 mantêm o caminho escalar F32 de decodificação exata. As tolerâncias dos testes foram definidas por caminho (2% em `mat_vec`, 3% em logits sintéticos).
- **2026-12-24 — Limiar paralelo:** `PARALLEL_MIN_WORK = 3_000_000` pesos medido em `i5-13400F`; com o `SpinPool` o custo de sincronização caiu para ~1–5 µs, mas o limiar foi mantido para evitar paralelizar operações minúsculas.
- **2026-12-24 — Prefill em lote:** `LlamaModel::forward` usa lotes de até 64 tokens com atenção causal (`attention_batch`) e cache escrito por lote; o token único continua no caminho incremental. `mat_mul` quantizado usa a linha do peso no laço externo e os tokens no interno, o que reutiliza a linha em cache; o resultado é idêntico ao `mat_vec` por token (testes e paridade do TinyLlama inalterados).
- **2026-12-24 — Qwen2 inicial:** suporte via `Architecture::Qwen2` no mesmo `LlamaModel` (metadados `qwen2.*`, RoPE `Neox`, viés em Q/K/V com `add_bias_in_place`); tokenizer BPE `qwen2` e template `ChatMl` já existentes. Validado com modelo sintético e referência independente; falta apenas um GGUF real.
- **2026-12-24 — Stop sequences e penalidades:** `StopSequences` retém sufixos que podem iniciar uma parada e corta antes dela; `frequency_penalty`/`presence_penalty` usam janela `repeat_last_n` com contagem determinística (`BTreeMap`). `logprobs`/`top_logprobs` ficam para uma extensão do sampler.
- **2026-12-24 — Servidor HTTP:** `lobster-server` usa `TcpListener` + thread por conexão + `serde_json` em vez de tokio/axum (dependência mínima, servidor local síncrono). `Backend: Send + Sync` permite compartilhar `Runtime` entre conexões; cada requisição tem KV cache próprio. O streaming SSE retorna `false` no callback quando a escrita falha, cancelando a geração; sem auth nesta fase (bind padrão `127.0.0.1`).
- **2026-12-24 — Templates de conversa:** em vez de embutir um motor Jinja completo, o runtime detecta templates conhecidos pelo conteúdo (`RoleTags`/TinyLlama e `ChatMl`/Qwen) e rejeita os demais com `UnsupportedChatTemplate`. O CLI `chat` re-renderiza todo o histórico a cada turno e reinicia a sessão (correto, porém reprocessa o prompt); cache incremental entre turnos fica para o servidor.
- **2026-12-24 — Amostragem e streaming:** `Runtime::generate` usa callback `FnMut(u32) -> bool` (retornar `false` cancela) em vez de threads/canais, mantendo o runtime síncrono e testável; EOS não é emitido nem entra na lista gerada. O RNG é xorshift64* com semente explícita (determinístico entre execuções). O cache fica com prompt + tokens gerados, exceto o último quando a geração para (mesma semântica de `generate_greedy`).
- **2026-12-24 — Carga zero-copy (mmap):** tensores quantizados podem compartilhar uma faixa do mmap via `SharedBytes` (`Arc<dyn AsRef<[u8]> + Send + Sync>`), sem dependência de `memmap2` no core; o `GgufFile` mantém `Arc<Mmap>` e o `Arc` vive dentro do tensor mesmo após descartar o arquivo. A troca é intencional: carga quase instantânea e ~630 MB menos de RAM, ao custo de page faults no primeiro prefill (o llama.cpp também paga esse custo). Tensores densos F32/F16 (normas) continuam copiados.
- **2026-12-25 — CPU: caminhos F32, Q8_K em cache, Workspace e repack Q4_K 8×8:** `ops_f32.rs` usa slices F32 diretos em `rms_norm`/`rope`/`attention` (simples e em lote), `swiglu` e `add`; `q8_cache.rs` quantiza a ativação em Q8_K uma vez por identidade de conteúdo (`Tensor::content_id`, invalidado a cada acesso mutável), reutilizada entre Q/K/V e gate/up; o Workspace de decode fica no `KvCache` (o `BatchWorkspace` do prefill ainda é alocado por chunk). `CpuBackend` repacka pesos Q4_K em 8×8 (`block_q4_Kx8` do llama.cpp, mesmos bytes) na carga via `Backend::preload_linear_weights` (ou na primeira chamada), com GEMV e GEMM de 4 tokens AVX2; 134 pesos, 455,1 MB de RAM extra no TinyLlama Q4_K_M, preload ~0,25–0,45 s. Medição (mesma máquina, 4 threads, prompt 16/gen 8, janela calma): prefill 135,4→115,6 ms (118→138 tok/s, +17%) e decode 244,7→258,8 ms (~-6%, dentro da variação); microbenchmark GEMV 5632×2048: 0,416→0,371 ms (-11%). Em janelas interleaved com carga de fundo, prefill +14–42% e decode ±3%. `ultimo_token` 29958 antes/depois; testes comparam kernels repackados com a referência escalar Q8_K (1e-4). llama-bench local (AVX2, `GGML_NATIVE=OFF`, 4 threads): pp16 203–237 tok/s e tg8 35–41 tok/s com a máquina em uso; ambiente não ficou ocioso em nenhuma medição.
- **2026-12-24 — Kernels bloqueados de 4 tokens + SpinPool:** `q4_k_group4.rs` e `q6_k_group4.rs` reutilizam o bloco de peso decodificado entre 4 tokens Q8_K; com o `SpinPool`, a medição lado a lado (TinyLlama Q4_K_M, i5-13400F, prompt 16/gen 8 vs llama.cpp prompt 17/n 9) ficou em 4 threads: decode ~29,7 contra ~31,6–33,8 tok/s (~88–94%) e prefill ~98,9 contra ~119–130 tok/s (~77–83%); em 6 threads prefill ~110,0 e decode ~29,3 tok/s; 8 threads não melhorou (núcleos P/E). A Fase 5 (Android) foi adiada por decisão do usuário; NEON, repack/layouts intercalados e carga zero-copy ficam registrados como pendências.
- **2026-12-24 — Runtime mínimo:** Fase 2 entrega apenas carregamento + forward + greedy; sampling, templates, streaming e cancelamento ficam para a Fase 6.
- **2026-12-24 — F16 no core-quant:** `F16` foi movido para `lobster-core-quant` (que não depende de nenhum outro crate) e re-exportado por `lobster-core-tensor`; os blocos quantizados precisam converter escalas F16 sem criar dependência circular.
- **2026-12-24 — Pesos quantizados no Tensor:** `Tensor` ganhou armazenamento `Quantized` com bytes de blocos; `to_f32`/`get_f32` dequantizam sob demanda para referência/testes, enquanto os kernels de inferência consomem `as_bytes` bloco a bloco em buffers fixos na pilha.
- **2026-12-24 — Quantizadores de referência:** Q8_0 e Q4_0 seguem o ggml; Q4_K e Q6_K usam um esquema escalar determinístico documentado (válido para o layout, mas não bit a bit igual ao llama.cpp). Só a decodificação é usada na inferência.
- **2026-12-24 — Validação de dequantização:** vetores sintéticos e hashes de blocos reais do TinyLlama foram gerados por implementação independente em Python a partir do layout do ggml (llama.cpp, MIT); os testes conferem igualdade exata dos bits `f32`.
- **2026-12-24 — TinyLlama real:** carrega 135 tensores Q4_K, 21 Q6_K e 45 F32; forward escalar em release gera `"the city of Paris, which is the"` para o prompt "The capital of France is". Sem SIMD/threads o desempenho ainda é baixo e fica para a Fase 4.

## Futuro — multimodal (mídias) e reuso do Core

> Roadmap detalhado de features futuras: [FUTURO.md](FUTURO.md).

- **Multimodal (`mtmd`/mídias):** fora do escopo atual; o Lobster é texto puro (GGUF + Llama). Suportar imagem/áudio/vídeo exigiria carregar `mmproj`/torres de visão ou áudio, pré-processamento de mídia, fusão de embeddings no prompt e operações adicionais no backend (convoluções, atenção sem KV cache etc.). Candidato a fase futura depois de Fase 6/7; `vendor/llama.cpp/tools/mtmd` fica apenas como referência de estudo.
- **Reuso do Core em áudio/imagem:** `lobster-core-tensor`, `lobster-core-quant`, `lobster-core-backend` e `lobster-core-cpu` não dependem de GGUF, Llama ou tokenizer; tensores, quantização, contrato de backend e kernels são genéricos. Porém o contrato atual é focado em transformer LLM (`rope`, `attention` com layout de KV cache `[n_kv, capacity, head_dim]`, `swiglu`, `embedding`); para difusão/áudio/imagem seriam necessárias operações novas (conv2d, GroupNorm/LayerNorm, upsampling, FFT/resample), dtypes/quantizações adicionais e talvez separar operações genéricas das específicas de transformer. Não há estabilidade de API nem FFI publicada; a separação de crates é intencional para permitir esse reuso, mas exigirá refatoração do contrato quando o caso concreto existir.

## Histórico

- **2026-12-27 — Qwen4 SIMD do token, pré-carga e empate no decode com o llama.cpp:**
  kernels AVX2/FMA para delta net, `exp`, HC (norma agrupada e sigmoide) e SSM
  (conv+SiLU, normas por cabeça e L2), com fallback escalar. `Qwen4Model::preload_weights`
  repacka Q4_K/Q6_K/Q8_0 dos pesos lineares na carga e fecha o orçamento de
  repack (nada mais é copiado durante a inferência; os 6,9 GB de Q4_K dos
  especialistas ficam no kernel bruto, ~1 ms/token de diferença). Em 4 threads
  fixados (i5-13400F, 10 núcleos/16 lógicos, todos ativos), mediana intercalada
  de 6 rodadas: decode `6,58` tok/s contra `6,77` do llama.cpp (empate dentro do
  ruído; ranges 6,09–7,69 contra 5,81–7,30), prefill `7,00` contra `12,38`
  (ainda token a token). O kernel Q4_K repackado concorda com o bruto a ~3e-7
  em pesos reais; no modelo a divergência cresce por amplificação de ponto
  flutuante nas camadas seguintes, não por bug. `cargo fmt --check`, clippy
  `-D warnings`, `cargo test --workspace` e check Android passam. Detalhes em
  [docs/qwen4-moe.md](docs/qwen4-moe.md).

- **2026-12-27 — Qwen4 prefill em lote (chunks com `mat_mul`):**
  `forward_tokens_with` processa o lote em chunks de
  `LOBSTER_QWEN4_PREFILL_CHUNK` (padrão 32) por `qwen4/prefill.rs`, com
  operações em lote para HC (`mix_batch`/`combine_batch`), delta net
  (projeções `mat_mul`), PLE (`embedding_batch` + `mat_mul`), QSA (Q/K/V,
  indexador e saída em `mat_mul`) e MoE (roteador + compartilhado em `mat_mul`
  e tokens agrupados por especialista). Mediana intercalada (2 rodadas, prompt
  16/gen 24, 4 threads fixados): prefill 11,71 tok/s (11,23–12,19) contra 12,51
  do llama.cpp (~94%, contra ~57% antes, ~1,67× de ganho); decode 5,86 contra
  6,71 (ruidoso). Perfil do chunk por token: mix 6,1, atenção 9,6, MoE 65,0
  (gate/up 38,3, down 24,6). Próxima etapa: o MoE em lote ainda perde para o
  decode porque `gate`/`up` das camadas 0–7/32–39 são IQ4_XS e `down` 0–31 é
  Q5_K, formatos sem kernel de 4 tokens no `mat_mul` (caem em `dot_row_with`
  por token). Testes novos em `qwen4/tests/hc_batch.rs`,
  `qwen4/tests/qsa_batch.rs` e `moe/tests/batch.rs`; fmt, clippy
  `-D warnings`, `cargo test --workspace` (98 binários ok) e check Android
  passam. Detalhes em [docs/qwen4-moe.md](docs/qwen4-moe.md).

- **2026-12-27 — Qwen4 MoE (grupo misto, downs agrupados, spin adaptativo):**
  o gate/up dos especialistas rodava em um fio porque o especialista
  compartilhado (Q8_0) entrava no mesmo `mat_vec_group` dos 16 roteados e um
  grupo misto com Q8_0 cai no laço sequencial do backend CPU; o compartilhado
  saiu para um grupo próprio. Os 8 `down` passaram a usar o novo
  `Backend::mat_vec_many` (um despacho do pool com entrada por produto) e o
  spin do pool virou adaptativo (2 ms só com `threads * 4 <=` lógicos). Com
  4 threads fixados e prompt 16/gen 24, a mediana intercalada subiu de
  2,76/3,31 para 3,91/4,55 tok/s (+42%/+37%) e a MoE caiu de ~163 para
  ~72 ms/token; a geração greedy de 8 tokens ficou idêntica. Detalhes em
  [docs/qwen4-moe.md](docs/qwen4-moe.md).

- **2026-12-27 — Qwen4 35B-A3B (MoE, multi-shard):** o motor executa
  `general.architecture = "qwen4exp"` de dois shards em CPU, com
  hyper-connections, 30 camadas lineares (delta net), QSA com indexador, PLE
  por n-grama e IMRoPE por seções. `lobster generate` gera texto coerente no
  arquivo real e o primeiro token greedy coincide com o llama.cpp em 5 de 5
  prompts; em 15 posições de um texto de 32 tokens, 14 têm o mesmo top-1 e
  todas o mesmo top-4. Desempenho no i5-13400F com 4 threads: prefill de 16
  tokens ~1,5 tok/s (llama.cpp 21,8) e decode ~1,5 tok/s (llama.cpp 7,4) —
  o prefill é sequencial e o decode escalar, então a otimização vem depois da
  paridade. Template com bloco de raciocínio e prefill em lote continuam
  pendentes. Detalhes em [docs/qwen4-moe.md](docs/qwen4-moe.md).

- **2026-12-24:** Fase 0 concluída; Fase 1 iniciada com leitor GGUF, CLI `inspect` e testes.
- **2026-12-24:** Tokenizer SentencePiece adicionado com paridade validada contra vetores do llama.cpp; testes opt-in com TinyLlama real.
- **2026-12-24:** Tokenizer BPE GPT-2 adicionado (pré-tokenizadores gpt-2, llama3 e qwen2) com paridade validada em 4 fixtures do llama.cpp; Fase 1 concluída no escopo SPM + BPE.
- **2026-12-24:** Fase 2 concluída no escopo F32/F16: Core tensorial, contrato de backend, CPU escalar, modelos Llama (config, pesos, KV cache, forward) e runtime mínimo com geração greedy; 120 testes aprovados no workspace.
- **2026-12-24:** Fase 3 concluída: blocos e dequantização em `lobster-core-quant`, tensores quantizados, kernels `mat_vec`/`embedding` na CPU, carregamento no modelo Llama e validação com TinyLlama real; paridade direta com llama.cpp compilado localmente (logits com `rel_l2 = 0,0167`, `cosine = 0,99986`, top-1 e 8 tokens greedy idênticos) e correção do RoPE do Llama para pares consecutivos (`Normal`). 146 testes aprovados + 6 opt-in.
- **2026-12-24:** Fase 4 (parcial): CLI `bench`, kernels AVX2/FMA Q4_K/Q6_K × Q8_K com dispatch em runtime, pool Rayon e `with_threads` no backend/runtime, limiar paralelo medido; benchmark registrado (decode ~20,2 tok/s em 4 threads contra ~35,4 tok/s do llama.cpp; prefill ~19,4 contra ~137 tok/s); 156 testes aprovados + 6 opt-in. Pendentes: NEON, prefill em lote, layouts intercalados/repack e carga zero-copy.
- **2026-12-24:** Prefill em lote implementado (operações `mat_mul`, `embedding_batch`, `rms_norm_batch`, `rope_batch`, `attention_batch`, `KvCache::write_batch`, `LlamaModel::forward_batch` com chunks de 64): prefill ~29,7–31,8 tok/s em 4/8 threads (~1,6× sobre o token a token), logits/greedy idênticos; 163 testes aprovados + 6 opt-in. Fase 5 (Android) adiada por decisão do usuário.
- **2026-12-24:** Kernels AVX2/FMA bloqueados de 4 tokens (Q4_K/Q6_K × 4×Q8_K) adicionados ao `mat_mul`: prefill ~91–119 tok/s e decode ~25,8–26,2 tok/s; ~70–82% do llama.cpp em 4–8 threads, logits/greedy idênticos; 165 testes aprovados + 6 opt-in.
- **2026-12-24:** Rayon substituído por `SpinPool` próprio (espera ativa de 100 µs, sem dependência externa): decode ~29,1–29,7 tok/s e prefill ~98,9–110,0 tok/s em 4–6 threads (~77–94% do llama.cpp em 4 threads), logits/greedy idênticos; 169 testes aprovados + 6 opt-in.
- **2026-12-24:** Carga zero-copy do mmap para tensores quantizados (`SharedBytes`, `from_quantized_shared`, `GgufFile::tensor_shared`): carga caiu para ~0,015–0,04 s e ~630 MB deixam de ser copiados; primeiro prefill absorve page faults (~26–27 tok/s, ~0,6 s para 16 tokens) mas o tempo até o primeiro token cai; logits/greedy idênticos; 170 testes aprovados + 6 opt-in.
- **2026-12-24:** Fase 6 iniciada: módulo de amostragem (temperatura, top-k, top-p, min-p, penalidade de repetição, RNG determinístico), `Runtime::generate` com streaming/cancelamento/EOS e CLI `lobster generate`; testado no TinyLlama com greedy e amostragem; 183 testes aprovados + 6 opt-in.
- **2026-12-24:** Templates de conversa (`ChatMessage`, `ChatTemplate` RoleTags/ChatMl) e CLI `lobster chat` one-shot/interativo com histórico multturno e streaming; testado no TinyLlama; 190 testes aprovados + 6 opt-in.
- **2026-12-24:** `lobster-server` criado com API OpenAI-compatible (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, SSE streaming, erros JSON) usando `TcpListener` + `serde_json`; `Backend: Send + Sync`; testado manualmente no TinyLlama (chat, completion e streaming); 196 testes aprovados + 6 opt-in.
- **2026-12-24:** Fase 6 concluída no escopo inicial: penalidades de frequência/presença, `StopSequences` (CLI e servidor), suporte inicial a Qwen2 (config, RoPE Neox, viés Q/K/V, `add_bias_in_place`, testes sintéticos contra referência) e servidor com `stop`/penalidades; testado stop `["."]` no TinyLlama (JSON e SSE); 205 testes aprovados + 6 opt-in.
- **2026-12-24:** Fase 7 concluída no escopo inicial: crates `lobster-core-vulkan` (SPIR-V embutido gerado com `naga`) e `lobster-core-wgpu` (`wgpu 27`), 11 shaders WGSL por backend, operações densas/quantizadas/atenção/validação espelhando o contrato CPU, métricas por fase, testes de integração e exemplos `bench_product_{vulkan,wgpu}`; validados no RX 7600 contra o CPU.
- **2026-12-24:** Fase 7 ampliada: `--backend cpu|vulkan|wgpu` no CLI e servidor (CPU padrão), cache LRU de pesos por `Tensor::content_id()` nos dois backends GPU, buffers `DEVICE_LOCAL` com staging no Vulkan (corrige o `ERROR_DEVICE_LOST`/TDR do RX 7600 causado por despacho Q6_K de ~2,8 s sobre memória host-visível), benchmarks de produto em cache aquecido e inferência completa TinyLlama nos três backends com o mesmo último token greedy; 100% de acerto no cache após aquecimento, GPU ainda mais lenta que CPU por sincronização/transferência por operação.
