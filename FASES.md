# Fases do Lobster

Acompanhamento das fases definidas no plano. Regras de execução e definição de
concluído: [AGENTS.md](AGENTS.md). Plano completo:
[Plano Lobster - motor de inferência GGUF em Rust puro.md](Plano%20Lobster%20-%20motor%20de%20infer%C3%AAncia%20GGUF%20em%20Rust%20puro.md).

Uma fase só é marcada como **Concluída** quando todos os itens do critério de
pronto forem atendidos e validados. O que já foi implementado é registrado de
forma resumida; detalhe de implementação, benchmark e validação fica nos
documentos de cada tema em `docs/`.

## Visão geral

| Fase | Entrega | Status |
| --- | --- | --- |
| 0 | Workspace, crates iniciais e CI | **Concluída** (validação Linux/WSL pendente) |
| 1 | Leitor GGUF, tokenizer e CLI de inspeção | **Concluída** no escopo SPM + BPE GPT-2 |
| 2 | Core mínimo e CPU escalar F32/F16 | **Concluída** |
| 3 | Quantização Q8_0, Q4_0, Q4_K e Q6_K | **Concluída** |
| 4 | CPU SIMD e multithread | **Parcial** — AVX2/FMA/VNNI implementados; NEON e kernel Q4_0 pendentes |
| 5 | Android ARM64 | **Adiada** por decisão do usuário |
| 6 | Runtime e servidor | **Concluída** no escopo inicial |
| 7 | Backends GPU Vulkan e WGPU | **Concluída** no escopo inicial |
| 11 | MoE e multi-shard (Qwen4 35B-A3B) | **Parcial** — roda no GGUF real em CPU, com paridade e benchmark medidos |

## Implementado

- **Fase 0 — Workspace e CI:** crates iniciais, targets e CI implementados.
- **Fase 1 — GGUF e tokenizer:** leitor GGUF v2/v3 com validação de
  metadados, tensores e alinhamento; mmap somente-leitura; tokenizers
  SentencePiece e BPE GPT-2 (pré-tokenizadores `gpt-2`, `llama3`, `qwen2`,
  `qwen35`); CLI `inspect`. Paridade de tokens validada contra fixtures do
  llama.cpp.
- **Fase 2 — Core escalar:** tensor, contrato de backend, CPU escalar
  F32/F16, modelo Llama com KV cache e geração greedy implementados.
- **Fase 3 — Quantização:** Q8_0, Q4_0, Q4_K e Q6_K implementados
  (dequantização e kernels de inferência), com paridade numérica contra o
  llama.cpp validada no TinyLlama real.
- **Fase 4 — CPU SIMD e multithread:** AVX2/FMA e AVX-VNNI, pool próprio
  (`SpinPool`, spin adaptativo), prefill em lote, kernels bloqueados de
  múltiplos tokens, repack 8×8 (Q4_K, Q6_K, Q8_0), carga zero-copy do mmap,
  atenção/SwiGLU vetorizados e pré-carga de pesos implementados e medidos
  contra o llama.cpp. Inclui o caminho Gemma 4 E2B (prefill em lote, atenção
  em janela, PLE) com decode na faixa de 19–20 tok/s em CPU.
- **Fase 6 — Runtime e servidor:** sampling (temperatura, top-k/top-p/min-p,
  penalidades, stop sequences), streaming com cancelamento, templates
  conhecidos (`RoleTags`, `ChatMl`, `Gemma4` e `Qwen4` em texto puro), Qwen2
  inicial, CLIs `generate`/`chat` e servidor HTTP OpenAI-compatible com SSE,
  autenticação Bearer opcional (`--api-key`), limite de concorrência
  (`--max-concurrency`), `logprobs`/`top_logprobs` em respostas não-streaming
  e teste e2e opt-in implementados.
- **Fase 7 — GPU Vulkan e WGPU:** os dois backends implementados, com
  integração opcional no runtime/CLI/servidor (`--backend`), cache LRU de
  pesos, memória `DEVICE_LOCAL` no Vulkan, pool de buffers, upload em
  pipeline, shaders quantizados especializados, plano de execução residente
  (um submit por forward), KV cache persistente na GPU e pré-carga em lote.
  Validados no RX 7600; no TinyLlama, Vulkan fica na faixa do llama.cpp
  Vulkan em estado estacionário e o WGPU supera o CPU no decode.
- **Fase 11 — MoE e Qwen4 35B-A3B:** implementados leitura multi-shard
  (`GgufSet`), IQ4_NL/IQ4_XS/Q5_K, MoE genérico com roteador e especialista
  compartilhado, hyper-connections, delta net, QSA com indexador, PLE por
  n-grama com gather do shard 2, IMRoPE por seções, runtime/CLI/servidor
  aceitando o primeiro shard, kernels AVX2 de Q5_K/IQ4_XS, agrupamento de
  gate/up/down dos especialistas, SIMD do token, pré-carga de pesos lineares
  e prefill em lote. Paridade com o llama.cpp dentro da regra adotada
  (top-1 em 14 de 15 posições, top-4 igual em todas; a troca é quase
  empate). Benchmark em CPU (i5-13400F, 4 threads fixados em P-cores,
  medição intercalada): prefill em lote ~20,0 tok/s contra ~19,2 do
  llama.cpp no prompt 16 e ~34,5–35,4 contra ~35,8 no prompt 128; decode ~6,7
  contra ~7,3 tok/s na última janela (já empatou em janela anterior). O
  forward/draft especulativo do MTP (`nextn`, bloco 40) foi implementado e é
  opt-in (`LOBSTER_QWEN4_MTP=1`), com cache próprio, verificação em lote do
  tronco e rollback recorrente; greedy bate o caminho normal no teste real
  opt-in. Detalhes, decisões e números em [docs/qwen4-moe.md](docs/qwen4-moe.md).

## Pendente

- Validar build/testes em Linux via WSL.
- Pré-tokenizadores e modelos de tokenizer adicionais; testar `inspect` e
  tokenizer em mais GGUFs reais.
- Quantizadores Q4_K/Q6_K bit a bit compatíveis com o llama.cpp (hoje só a
  decodificação/inferência é compatível).
- NEON (aarch64) e validação em aparelho Android real (Fase 5).
- Kernel AVX2 dedicado para Q4_0.
- Benchmarks em hardware mais limitado e em ambiente ocioso.
- Validação com GGUF Qwen2/Qwen2.5 real; templates Jinja arbitrários; cache
  incremental entre turnos no `chat`/servidor.
- Validar GPU em outro driver/hardware, incluindo adaptadores integrados.
- Qwen4: revisar o perfil de prefill após o `mat_mul_id` agrupado e o
  chunk 128, GPU híbrida e contexto longo (KV QSA e chaves do indexador em
  F16 e cache de repack de especialistas Q4_K opt-in já disponíveis; falta
  validar 1M). O forward/draft do MTP (`nextn`) foi implementado; faltam
  benchmark intercalado contra o llama.cpp e tratar a paridade batch-vs-token
  (quase-empates numéricos podem divergir do greedy de token único).

## Decisões registradas

- **Escopo de modelos:** o Lobster é especializado em modelos eleitos, até
  35B no total e MoE até A7B ativo, para PC doméstico com quantização
  honesta. Não é um motor genérico para todo LLM.
- **Sem C/C++ no motor:** `vendor/llama.cpp` e `vendor/ggml` são apenas
  referência de formato, fórmula, fixture e benchmark, fora do workspace.
- **CPU é o caminho obrigatório** e o padrão; GPU é opcional atrás de flag.
- **Multimodal fora do escopo atual:** o Lobster é texto puro. Suportar
  imagem/áudio/vídeo exigiria `mmproj`, pré-processamento de mídia e
  operações novas no backend; candidato a fase futura.
- **Reuso do Core:** os crates de tensor, quantização, backend e CPU não
  dependem de GGUF nem de tokenizer, mas o contrato atual é focado em
  transformer LLM; reuso em áudio/imagem exigirá refatoração quando houver
  caso concreto.
- **Paridade numérica:** diferenças residuais contra o llama.cpp vêm de
  quantização de ativações em Q8_K e ordem de acumulação; cada modelo define
  sua tolerância documentada (TinyLlama: `rel_l2 < 0.02`, `cosine > 0.999`;
  Qwen4: regra de top-1/top-4/margem em `docs/qwen4-moe.md`).
- **Memória:** pesos quantizados compartilham o mmap sem cópia; repack tem
  orçamento único e não copia o modelo inteiro (os especialistas do Qwen4
  não são repackados na carga).

## Histórico

- **2026-12-28 — Qwen4 MTP:** forward/draft especulativo do bloco `nextn`
  implementado (cache MTP próprio, `h_nextn` do tronco, verificação em lote e
  rollback recorrente), opt-in via `LOBSTER_QWEN4_MTP=1`; testes sintéticos e
  paridade greedy no GGUF real (opt-in) passando. Benchmark intercalado contra
  o llama.cpp e o tratamento de quase-empates batch-vs-token ficam pendentes.
- **2026-12-27 — Qwen4 35B-A3B:** MoE multi-shard rodando no GGUF real em
  CPU, paridade de logits dentro da regra adotada, kernels Q5_K/IQ4_XS,
  agrupamento de especialistas, spin adaptativo, SIMD do token, pré-carga de
  pesos, empate no decode com o llama.cpp (6,58 contra 6,77 tok/s) e prefill
  em lote a ~94% (11,71 contra 12,51 tok/s).
- **2026-12-26 — Gemma 4 e CPU:** prefill do Gemma 4 E2B Q4_K_M acima do
  llama.cpp na janela medida (~615 contra 392,9 tok/s em prompt 512) e
  decode perto do teto de banda de memória; otimização de decode em CPU
  suspensa nesse ponto.
- **2026-12-25 — GPU residente e kernels:** plano de execução residente e KV
  cache persistente nos dois backends GPU, shaders quantizados
  especializados, Q4_K GEMM4 com AVX-VNNI, repack Q6_K 8×8 e benchmark Q8_0
  com prefill ~2,26× o llama.cpp VNNI e decode empatado.
- **2026-12-24 — Fundação:** workspace, leitor GGUF, tokenizers, core
  escalar, quantização, paridade com o llama.cpp no TinyLlama, SIMD/threads,
  prefill em lote, `SpinPool`, carga zero-copy, runtime/servidor, Qwen2
  inicial e os backends Vulkan/WGPU com cache de pesos.
