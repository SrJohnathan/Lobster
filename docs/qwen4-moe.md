# Plano — MoE, multi-shard e Qwen4 35B-A3B (`qwen4exp`)

Este documento planeja o suporte a **MoE** e à arquitetura **Qwen4 35B-A3B**
(`general.architecture = "qwen4exp"`) em dois eixos:

- **Parte A — infraestrutura genérica:** leitura de GGUF em vários shards
  (o modelo local tem duas partes), tipos quantizados que o modelo usa e uma
  camada MoE reutilizável (roteador, top-k, especialistas selecionados e
  especialista compartilhado).
- **Parte B — arquitetura Qwen4:** bloco híbrido com 30 camadas de atenção
  linear (delta net) e 10 camadas de atenção completa com índice QSA,
  hyper-connections, embeddings PLE por n-grama e a tabela de 11,52 GB no
  segundo shard.

Fora do escopo inicial: camada MTP (`nextn`, bloco 40), multimodal, GPU,
contexto nativo de 1M tokens, tools/thinking/mídia no template e kernels
específicos de alto desempenho antes de medir o caminho correto.

## Arquivos locais e referência

| Item | Caminho | Tamanho |
| --- | --- | ---: |
| Shard 1 | `E:\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,66 GB |
| Shard 2 | `E:\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,52 GB |
| Total | | 35,18 GB (32,8 GiB) |
| Referência | `vendor/llama.cpp` commit `0fd7adf` | — |
| Fonte da arquitetura | `vendor/llama.cpp/src/models/qwen4exp.cpp`, `llama-memory-hybrid-idx.cpp` | — |
| Binário de referência | `vendor/llama.cpp/build-bench-static/bin/llama-bench.exe` | — |

O llama.cpp já implementa `qwen4exp` (esqueleto, hyper-connections, QSA,
PLE, delta net e MTP) e serve de referência de comportamento; não entra no
motor. A máquina tem 63,8 GB de RAM (37,5 GB livres na coleta dos dados).

## Dados observados no GGUF

### Metadados principais

| Chave | Valor |
| --- | --- |
| `qwen4exp.block_count` | 41 (40 do tronco + 1 MTP) |
| `qwen4exp.embedding_length` | 2048 |
| `qwen4exp.attention.head_count` / `head_count_kv` | 16 / 2 |
| `qwen4exp.attention.key_length` / `value_length` | 256 / 256 |
| `qwen4exp.context_length` | 1 048 576 |
| `qwen4exp.rope.freq_base` / `dimension_count` / `dimension_sections` | 10 000 000 / 64 / `[11, 11, 10, 0]` |
| `qwen4exp.attention.recurrent_layers` | `[bool; 41]` — 30 lineares + 11 completas (inclui MTP) |
| `qwen4exp.attention.compress_ratios` | `4` nas camadas completas, `0` nas lineares |
| `qwen4exp.expert_count` / `expert_used_count` | 256 / 8 |
| `qwen4exp.expert_feed_forward_length` / `expert_shared_feed_forward_length` | 512 / 512 |
| `qwen4exp.ssm.conv_kernel` / `state_size` / `group_count` / `time_step_rank` / `inner_size` | 4 / 128 / 16 / 32 / 4096 |
| `qwen4exp.hyper_connection.count` / `low_rank` | 4 / 256 |
| `qwen4exp.attention.indexer.head_count` / `key_length` / `top_k` | 4 / 128 / 2048 |
| `qwen4exp.ple.layers` / `ngram_size` / `heads_per_ngram` / `conv_kernel` | `[1]` / 3 / 8 / 4 |
| `qwen4exp.embedding_length_per_layer_input` | 128 |
| `qwen4exp.ple.layer_multipliers` | `[23703573157769, 20109073645365, 8052911324071]` |
| `qwen4exp.ple.head_offsets` / `head_vocab_sizes` | 16 valores cada (faixas de ~10M linhas) |
| `qwen4exp.nextn_predict_layers` | 1 |
| `tokenizer.ggml.model` / `pre` | `gpt2` / `qwen4` |
| `tokenizer.ggml.tokens` / `merges` | 248 320 / 247 587 |

### Camadas e tensores

- 912 tensores no total (911 no shard 1, 1 no shard 2).
- **Camadas lineares (30):** `0, 1, 2, 4, 5, 6, … 38`. Tensores:
  `attn_qkv_gate` Q8_0 `[2048, 12288]`, `ssm_beta_alpha` Q8_0 `[2048, 64]`,
  `ssm_conv1d` F32 `[4, 8192]`, `ssm_a`/`ssm_dt` F32 `[32]`,
  `ssm_norm` F32 `[128]`, `ssm_out` Q8_0 `[4096, 2048]`.
- **Camadas completas (10):** `3, 7, 11, 15, 19, 23, 27, 31, 35, 39`.
  Tensores: `attn_q` Q8_0 `[2048, 8192]` (Q e gate intercalados por cabeça),
  `attn_k`/`attn_v` `[2048, 512]`, `attn_q_norm`/`attn_k_norm` F32 `[256]`,
  `attn_output` Q8_0 `[4096, 2048]`, `indexer.q_proj` BF16 `[2048, 512]`,
  `indexer.k_proj` BF16 `[2048, 128]`, `indexer.q_norm`/`k_norm` F32 `[128]`.
- **MoE em todas as camadas:** `ffn_gate_inp` F32 `[2048, 256]`,
  `ffn_gate_exps` `[2048, 512, 256]`, `ffn_up_exps` `[2048, 512, 256]`,
  `ffn_down_exps` `[512, 2048, 256]`; especialista compartilhado:
  `ffn_gate_inp_shexp` F32 `[2048]`, `ffn_gate_shexp`/`ffn_up_shexp`
  Q8_0 `[2048, 512]`, `ffn_down_shexp` Q8_0 `[512, 2048]`.
- **Hyper-connections em todas as camadas:** `hc_attn_norm`/`hc_ffn_norm`
  F32 `[8192]`, `hc_attn_up`/`hc_ffn_up` Q8_0 `[256, 8192]`,
  `hc_attn_down_inject`/`hc_ffn_down_inject` Q8_0 `[8192, 260]`
  (256 de baixo rank + 4 de injeção, combinados). No topo:
  `output_hc_norm` F32 `[8192]`, `output_hc_down` Q8_0 `[8192, 256]`,
  `output_hc_up` Q8_0 `[256, 8192]`, `output` Q8_0 `[2048, 248320]`.
- **PLE (só camada 1):** `ple_conv1d` F16 `[4, 8192]`,
  `ple_key` BF16 `[2048, 8192]`, `ple_value` BF16 `[2048, 2048]`,
  `ple_norm_conv`/`ple_norm_key`/`ple_norm_query` F32 `[8192]`.
- **Tabela PLE (shard 2, sozinha):** `per_layer_token_embd.weight` IQ4_NL
  `[128, 160003584]` (11,52 GB).
- **MTP (bloco 40):** camada completa + MoE + `nextn.eh_proj`, `nextn.enorm`,
  `nextn.hnorm`, `nextn.hc_head_norm`, `nextn.hc_head_down`, `nextn.hc_head_up`.
- **Globais do shard 1:** `token_embd` Q5_K `[2048, 248320]` (0,35 GB),
  `output` Q8_0 (0,54 GB).

Tipos dos pesos dos especialistas por camada:

| Camadas | `ffn_gate_exps` / `ffn_up_exps` | `ffn_down_exps` |
| --- | --- | --- |
| 0–7 | IQ4_XS | Q5_K |
| 8–31 | Q4_K | Q5_K |
| 32–39 | Q5_K | Q6_K |
| 40 (MTP) | Q5_K | Q5_K |

Bytes por tipo (shard 1): Q5_K 9,80 GB, Q4_K 7,25 GB, Q8_0 2,40 GB,
IQ4_XS 2,28 GB, Q6_K 1,76 GB, F32 0,09 GB, BF16 0,07 GB, F16 <0,01 GB.
Shard 2: IQ4_NL 11,52 GB. Os especialistas somam ~20,7 GB; a tabela PLE,
11,52 GB.

### Algoritmos (do `qwen4exp.cpp`)

- **Hyper-connections:** 4 fluxos residuais `[2048, 4]` em vez de uma norma
  de camada. `build_hc_mix` faz RMSNorm agrupada por fluxo com gama
  `[2048, 4]`, projeta baixo rank 256 → SiLU → up 8192, gate sigmoide e média
  dos 4 fluxos para gerar a entrada do bloco; `hc_*_down_inject` gera o
  rank baixo e a injeção (escala 1/4). `build_hc_combine` usa
  `2 * sigmoid(inject)` por fluxo para espalhar a saída do bloco. O topo usa
  `output_hc_norm/down/up` em vez de `output_norm`.
- **MoE:** roteador `ffn_gate_inp` gera logits por especialista; softmax,
  top-8, gate; FFN SiLU dos 8 escolhidos; especialista compartilhado somado
  com gate próprio `sigmoid(x · ffn_gate_inp_shexp)`. Só os 8 escolhidos
  precisam ser lidos do arquivo mapeado.
- **Atenção linear (delta net):** projeta Q/K/V/Z (Q8_0), beta/alpha
  (`ssm_beta_alpha`), `beta = sigmoid`, `gate = -exp(ssm_a) * softplus(alpha + ssm_dt)`;
  conv causal depthwise (kernel 4) com histórico por sequência + SiLU; L2
  norm em Q/K; recorrência delta-net com estado `[128, 128]` por cabeça de
  valor (32 cabeças de valor, 16 de chave); norma gated com `ssm_norm` e `z`;
  projeção `ssm_out`.
- **Atenção completa QSA:** GQA 16/2, cabeça 256; Q e gate intercalados por
  cabeça em `attn_q`; RMSNorm em Q/K (`q_norm`/`k_norm`), IMRoPE com seções
  `[11, 11, 10, 0]`; gate sigmoide por cabeça na saída da atenção; `attn_output`.
- **Índice QSA (compressão 4):** para cada bloco de 4 células, a chave indexada
  é a média das 4 chaves cruas, seguida de RMSNorm e RoPE na posição do
  primeiro membro; a query do indexador (4 cabeças × 128) pontua os blocos
  com soma das cabeças retificadas e escala `1/sqrt(128)`; mantém os
  `top_k / 4 = 512` melhores blocos (2 048 células) mais a cauda incompleta;
  a atenção real roda só nas células selecionadas.
- **PLE (camada 1):** hash de n-grama no host:
  `mixed = xor_{j=0..n-1} token[j] * layer_multipliers[j]`,
  `linha = mixed % head_vocab_sizes[h] + head_offsets[h]` para n = 2 e 3,
  8 cabeças por n, 16 no total; EOS (ou predecessor ausente) reinicia a
  janela. Junta 16 linhas de 128 valores da tabela IQ4_NL e forma um vetor
  2048. `ple_key` e `ple_value` (BF16) geram chave/valor; norma agrupada por
  fluxo, produto escalar por fluxo → `sign(s) * sqrt(|s| / sqrt(2048))` →
  sigmoide (gate); valor com gate de 1 fluxo repetido nos 4; norma agrupada
  `ple_norm_conv`; conv causal depthwise dilatada (kernel 4, dilação 3,
  histórico por sequência) + SiLU; soma ao residual HC da camada 1.
- **Tokenizer:** pré-tokenizador `qwen35` do llama.cpp (`unicode_split_qwen35`)
  e `ignore_merges = true` (se o texto já existe no vocabulário, não aplica
  merges); `clean_spaces = false`.

## Lacunas atuais no Lobster

Estado em 2026-12-27. As linhas sem pendência foram fechadas nas fases
A0–B6.

| Área | O que existe hoje | O que falta |
| --- | --- | --- |
| GGUF multi-shard | `GgufSet` abre o primeiro shard, valida `split.no`/`split.count` e indexa os tensores de todos | — |
| Tipos quantizados | Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, F32/F16 no motor; Q5_K e IQ4_XS com kernel AVX2 × Q8_K; IQ4_NL no caminho escalar | kernel AVX2 de IQ4_NL (usado só na tabela PLE) |
| Tokenizer | pré `gpt2`, `llama3`, `qwen2`, `qwen35`/`qwen4` (`ignore_merges`), `gemma4` | — |
| Modelos | Llama/Qwen2 e Gemma 4 densos; Qwen4 com MoE, hyper-connections, PLE, delta net, QSA + indexer e IMRoPE por seções | FFN densa e tensor fundido `ffn_gate_up_exps` |
| Cache | KV, estados recorrentes das 30 lineares, histórico de conv, cache do indexador e histórico do PLE | — |
| Prefill | sequencial, um token por vez | chunks com atenções em lote e GEMM |
| Template | `RoleTags` e `ChatMl`; o `chat` usa o fallback ChatML no Qwen4 | template Qwen4 (Jinja com tools/thinking/mídia) |

## Arquitetura proposta

### Parte A — infraestrutura genérica

1. **Multi-shard em `lobster-llm-gguf`** (`split.rs`, ~200 linhas):
   - Novo tipo `GgufSet` com `open(path)` que aceita o primeiro shard
     (detecta `-0000i-of-0000N.gguf`) ou um arquivo único (comportamento atual
     preservado por `GgufFile::open`).
   - Lê `split.no`/`split.count`, deriva os nomes e abre cada shard; valida
     `split.no` contínuo, `split.count` igual em todos e
     `split.tensors.count` igual à soma dos tensores; rejeita nomes
     duplicados.
   - Mantém os `GgufFile` vivos (cada um com seu mmap) e expõe busca de tensor
     por nome que devolve fatia `SharedBytes` + informação do tensor; soma
     também bytes/tensores para `inspect`.
   - Erros específicos: shard ausente, contagem divergente, metadados de split
     inválidos, tensor duplicado. Testes com arquivos GGUF sintéticos pequenos
     de 2 shards e casos de corrupção.
2. **Quantização em `lobster-core-quant`:**
   - `iq4_nl.rs` (32 valores/18 bytes, tabela `kvalues_iq4nl`) e `iq4_xs.rs`
     (256 valores/136 bytes, escalas F16 + escalas 6 bits + nibbles), porte de
     referência do `ggml-quants.c` (MIT), com teste de layout e vetores de
     referência gerados do llama.cpp (fixtures pequenas versionadas).
   - Q5_K já tem dequantização de referência; expor dequantização/consumo por
     bloco para os kernels.
3. **Carregador de pesos e kernels CPU:**
   - `lobster-llm-models/src/weights.rs`: aceitar Q5_K (matrizes), IQ4_XS
     (especialistas) e IQ4_NL (tabela PLE) como tensores quantizados;
     manter BF16→F16 para os pesos BF16 pequenos (`ple_key`, `ple_value`,
     `indexer.*`).
   - `lobster-core-cpu`: começar com kernels escalares de referência para
     Q5_K e IQ4_XS (GEMV e GEMM) e gather de linha IQ4_NL; reutilizar o
     caminho Q8_K/cache e o repack Q4_K/Q6_K já existentes. Otimização SIMD
     só depois de medir (Q5_K tem 9,8 GB; IQ4_XS é só especialistas).
4. **MoE genérico em `lobster-llm-models/src/moe.rs`** (~200 linhas):
   - Roteador (matriz F32 `[n_embd, n_expert]`), softmax, top-k (8),
     renormalização conforme `build_moe_ffn`; teste contra implementação
     escalar independente.
   - Especialistas como tensor 3D `[n_embd, n_ff, n_expert]`: selecionar as
     linhas do especialista escolhido direto no mmap e aplicar gate/up/SiLU/
     down; especialista compartilhado com gate sigmoide.
   - Sem cópia total dos 20,7 GB de especialistas; nenhum repack na carga.

### Parte B — modelo `qwen4exp` em `lobster-llm-models/src/qwen4/`

| Módulo | Responsabilidade (≈300 linhas cada) |
| --- | --- |
| `config.rs` | `Qwen4Config`: lê e valida todos os metadados (contagens > 0, arrays de 41, seções de RoPE, `compress_ratio` igual nas camadas QSA e divisor de `top_k`, faixas PLE sem sobreposição, `hc >= 2`, camada PLE linear); resumo `LlamaConfig` para o runtime |
| `weights.rs` | Mapa de tensores dos dois shards, opcionais (`down_inject` combinado ou separado, `gate_up_exps` combinado), recusa dos tensores MTP por ora sem erro |
| `hc.rs` | Hyper-connections: `mix` (norm agrupada, rank baixo, gate, média), `combine` (2·sigmoid), cabeça final (`output_hc_*`) |
| `delta_net.rs` | Camada linear: projeções QKVZ/beta/alpha, conv com histórico, L2 norm, recorrência delta net com estado, norma gated, `ssm_out` |
| `qsa.rs` | Camada completa: GQA com gate por cabeça, Q/K norm, IMRoPE, atenção causal; depois o indexador (pool de 4, top-512, seleção de células + cauda) |
| `ple.rs` | Hash n-grama no host, gather IQ4_NL do shard 2, `ple_key`/`ple_value`, gate, norma agrupada, conv dilatada, histórico |
| `cache.rs` | Cache híbrido: KV só nas 10 camadas completas, cache do indexador (chaves cruas + agrupadas), estados/conv das 30 lineares, histórico PLE e tokens anteriores para o hash |
| `math.rs` | Softmax, RMSNorm agrupada, L2 norm, SiLU, sigmoide, softplus, conv causal/depthwise, IMRoPE (seções) |
| `model.rs` | Forward token e em lote: embedding → HC inicial → camadas (PLE na 1, HC mix/atenção/HC combine, HC mix/FFN/HC combine) → cabeça HC final → `output` |

Integrações:

- `lobster-llm-runtime/src/model_dispatch.rs`: variantes `Model::Qwen4` /
  `Cache::Qwen4`; `Runtime::open`/`open_with_backend` passam a usar
  `GgufSet::open`; o carregamento em `inspect`/`bench`/`generate`/`chat`
  aceita o primeiro shard.
- `lobster-llm-tokenizer`: `PreTokenizer::Qwen35` (porte de
  `unicode_split_qwen35`, MIT) para `pre = "qwen4"`/`"qwen35"` e opção
  `ignore_merges` no BPE; testes com pares texto→ids conferidos no llama.cpp.
- Template: fallback Qwen4 no estilo ChatML (`<|im_start|>role\n...<|im_end|>\n`,
  `<think></think>` no assistente); Jinja completo com tools/thinking/mídia
  fica para uma fase posterior.

### Memória e desempenho esperados

- **Arquivo:** 35,18 GB mapeados por mmap (23,66 + 11,52 GB), sem cópia. O
  shard 2 só é tocado no gather PLE (16 linhas de 128 valores por token).
- **Pesos ativos por token (estimativa):** ~3,0–3,5 GB — ~2,4 GB de pesos
  não-especialistas (atenção/SSM/HC/shared/router/embedding/output) mais
  ~0,7 GB dos 8/256 especialistas. O decode será limitado por banda de
  memória; com os ~30 GB/s medidos neste host, o piso fica perto de
  ~10 tok/s por token único. Medir antes de otimizar.
- **KV cache por token:** ~40 KB/token nas 10 camadas completas (K+V F32,
  2 cabeças × 256) + ~10 KB/token do indexador; estados recorrentes
  ~60 MB fixos. Em contexto curto (4k–16k) é pequeno; 1M exigiria ~50 GB.
  O plano limita o contexto inicial a um valor configurável (ex.: 16k) e
  documenta a escala.
- **RAM de carga:** nenhuma cópia dos 20,7 GB de especialistas. Repack de
  Q5_K/IQ4_XS só se medido e em cache limitado (ex.: LRU por especialista),
  nunca na carga.

## Fases

Cada fase termina com `cargo fmt --check`, clippy, testes e atualização deste
documento/FASES quando aplicável. Testes com o GGUF real ficam opt-in
(`#[ignore]` + variável com o caminho do primeiro shard).

### Fase A0 — Multi-shard e inspeção (1–2 dias) — **concluída**

- `split.rs` em `lobster-llm-gguf` + `GgufSet`; `lobster inspect` no shard 1
  mostra 912 tensores, 41 blocos e os dois arquivos (tamanhos/offset base).
- Testes sintéticos de 1 e 2 shards, metadados divergentes, shard ausente e
  tensor duplicado.
- Critério: abrir os dois arquivos reais, localizar `per_layer_token_embd` no
  shard 2 e os demais no shard 1; `cargo test` do crate passa.
- **Resultado:** `GgufSet` em `crates/lobster-llm-gguf/src/split.rs` (nome do
  shard é 1-based, `split.no` é 0-based), testes em `tests/split.rs` (11) e
  `lobster inspect` no shard 1 mostra 912 tensores, 2 shards e a tabela PLE
  no shard 2.

### Fase A1 — IQ4_NL, IQ4_XS e Q5_K no motor (2–3 dias) — **concluída**

- Porte de referência `iq4_nl.rs` e `iq4_xs.rs`; testes com vetores gerados do
  llama.cpp e bordas de escala; Q5_K no carregador de pesos e kernels
  escalares de referência (GEMV/GEMM) no CPU; gather de linha IQ4_NL.
- Critério: dequantização idêntica à referência dentro da tolerância
  documentada; `mat_vec`/`mat_mul` Q5_K e IQ4_XS iguais à referência escalar;
  benchmark micro registrado.
- **Resultado:** `iq4_nl.rs` (32/18 B), `iq4_xs.rs` (256/136 B) e Q5_K com
  linha/quantização de referência em `lobster-core-quant`; vetores gerados por
  implementação independente em Python (`tests/reference_vectors_moe.rs`) e
  ida/volta de Q5_K em `tests/quantize.rs`. `DType` ganhou `Q5_K`, `IQ4_NL` e
  `IQ4_XS`; carregador (`weights.rs`), `mat_vec`/`mat_mul`, `embedding` e
  `dot_row` aceitam os três. Testes: `moe_quant.rs` (mat_vec, mat_mul, gather
  de linha IQ4_NL de 128 valores), `quant.rs`/`embedding.rs` com Q5_K e
  `quantized_forward.rs` com Q5_K.
- **Micro (1 thread, `[512, 2048]`, `examples/bench_moe_quant.rs`):** Q4_K
  0,020 ms (28,9 GB/s, kernel AVX2 Q8_K); Q5_K 1,037 ms (0,69 GB/s); IQ4_XS
  0,825 ms (0,68 GB/s); IQ4_NL 0,649 ms (0,91 GB/s). Os novos tipos ainda usam
  o caminho escalar F32; SIMD/repack fica para a Fase B6, depois de medir.
  GPU (Vulkan/WGPU) continua sem suporte a esses tipos.

### Fase A2 — MoE genérico (1–2 dias) — **concluída**

- `moe.rs`: roteador, top-k, especialista compartilhado, seleção de
  especialistas no tensor 3D; testes sintéticos (n_expert pequeno, empates,
  softmax) e comparação com fórmula independente.
- Critério: saída igual à referência escalar para 256/8 com pesos sintéticos;
  leitura seletiva comprovada (só 8 especialistas tocados).
- **Resultado:** `crates/lobster-llm-models/src/moe.rs` (submódulos
  `experts`, `layer`, `routing`, `scratch`) com `ExpertStack` (fatias
  quantizadas `[n_expert, linhas, colunas]` criadas na carga, sem cópia;
  `from_gguf` sobre `GgufSet` lê o tensor 3D do mmap) e `MoeLayer` (`router`,
  top-k com empate pelo menor índice, softmax estável, renormalização com
  soma clampada em 2^-14, escala opcional, gate sigmoide do compartilhado)
  e `MoeScratch`. Testes em `src/moe/tests/` (softmax/empate,
  renormalização, camada pequena com compartilhado contra referência
  escalar, 256/8 com os 248 especialistas não escolhidos preenchidos com
  escala NaN Q8_0 — só os 8 escolhidos são lidos — e validações) e
  `tests/moe.rs` (`from_gguf` 3D, ausente/forma/tipo denso).
  `cargo clippy --workspace --all-targets -- -D warnings` e testes de
  `lobster-llm-models` passam.

### Fase B1 — Config, hyper-connections e esqueleto (2–3 dias) — **concluída**

- `qwen4/config.rs`, `weights.rs`, `hc.rs`, `math.rs`; forward de um bloco
  denso sintético (embedding → HC mix → bloco identidade → HC combine →
  cabeça HC final).
- Critério: validação de metadados reais (rejeitar arquivos corrompidos em
  testes); saída do bloco HC bate com implementação escalar independente;
  `cargo test` sem o modelo real.
- **Resultado:** `src/qwen4.rs` com `config.rs` (+ `config/validate.rs`),
  `hc.rs` (+ `hc/scratch.rs`), `math.rs`, `weights.rs` e `model.rs`
  (`Qwen4Model`, esqueleto com blocos identidade). `Qwen4Config::from_gguf`
  valida todos os metadados usados (seções de RoPE, `recurrent_layers` ou
  derivado de `full_attention_interval`, `compress_ratio` comum > 1 que divide
  o `top_k`, SSM, MoE, HC > 1, indexador, PLE com uma camada linear e faixas
  de linhas sem sobreposição); `Qwen4Weights` usa o novo `TensorSource`
  (genérico para `GgufFile` ou `GgufSet`) e carrega embedding, saída, cabeça
  `output_hc_*` e os dois mixers HC de cada camada do tronco, aceitando
  `down_inject` combinado, `down` + `inject` separados ou só `down` na
  cabeça. Testes: unitários `tests/{math,hc}.rs` (7) contra referência
  escalar independente; integração `tests/qwen4_config.rs` (5, com ~30 casos
  de metadados corrompidos) e `tests/qwen4_model.rs` (2, esqueleto contra
  referência escalar independente, tokens 0/5/15); opt-in
  `tests/qwen4_real.rs` (`#[ignore]`, `LOBSTER_QWEN4_SHARD1`) validado nos
  dois shards reais: carrega 40 camadas + cabeça e executa o esqueleto com
  saída finita em ~1 s. Limitações: os buffers do esqueleto são alocados por
  chamada; blocos MTP e tensores de atenção/FFN/PLE/MoE ainda não são lidos.
  `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`
  e testes de `lobster-llm-models` passam.

### Fase B2 — Atenção completa e QSA (3–5 dias) — **concluída**

- `qsa.rs`: primeiro atenção GQA densa (sem índice) com gate por cabeça,
  Q/K norm, IMRoPE por seções e KV cache; depois indexador (pool de 4,
  top-512 + cauda, seleção de células).
- Critério: camada de atenção sintética igual à referência; depois com o
  modelo real, logits/top-1 de uma camada completa isolada (ou do modelo
  mínimo com camadas lineares trocadas) comparados ao llama.cpp.
- **Resultado:** `src/qwen4/qsa.rs` (+ `qsa/load.rs`, `qsa/indexer.rs`,
  `qsa/attention.rs`) e `src/qwen4/cache.rs` (+ `qsa_cache.rs`); `math.rs`
  ganhou RMSNorm por cabeça no lugar, softmax estável, RoPE Neox e IMRoPE por
  seções (posições iguais em texto equivale a Neox). `QsaLayer::load` lê
  `attn_q` (`[q | gate]` intercalados por cabeça), `attn_k/v/output`,
  `attn_q_norm/k_norm`, `indexer.q_proj/k_proj` (BF16 compactado) e
  `indexer.q_norm/k_norm`; o forward faz projeções, Q/K norm, IMRoPE, gate
  sigmoide por cabeça, grava K/V e chave crua do indexador no cache, agrupa
  blocos de `compress_ratio` (média → RMSNorm → RoPE Neox na posição do
  primeiro membro), pontua blocos por `sum_h relu(q_h·k_b)/sqrt(idx_dim)`,
  escolhe os `top_k/compress_ratio` melhores (empate pelo menor índice de
  bloco) mais a cauda incompleta e atende as células em ordem crescente
  (atenção escalar); o caminho denso usa `backend.attention` e serve de
  paridade. `Qwen4Cache` aloca K/V F32 e chaves só nas camadas não
  recorrentes, com `len/advance/reset` e erros de capacidade. Testes
  unitários `tests/qsa.rs` + `tests/qsa_ref.rs` (denso e indexado contra
  referência escalar independente que recalcula o prefixo, empate por menor
  bloco, entradas/cache/capacidade inválidos; 4 testes) e `tests/math.rs`
  (+3); integração `tests/qwen4_qsa.rs` (GGUF sintético, carga em camada
  completa e erros em lineares/fora do tronco); opt-in
  `tests/qwen4_real.rs` carrega a camada 3 real e executa 2 tokens com saída
  finita. Limitações: paridade numérica (logits/top-1) de camada real contra
  o llama.cpp fica para a B6 (não há comparador no repositório); buffers de
  projeção ainda são alocados por chamada; a camada QSA foi ligada ao
  `Qwen4Model` na B5; MTP e outros tensores seguem pendentes.
  `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`
  e testes de `lobster-llm-models` passam.

### Fase B3 — Delta net / atenção linear (4–6 dias) — **concluída**

- `delta_net.rs`: projeções, beta/alpha, conv causal com histórico, L2 norm,
  recorrência delta net, norma gated, `ssm_out`; estado e conv no cache.
- Critério: uma camada sintética igual à fórmula de referência; prefill em
  lote e decode incremental produzem a mesma saída para a mesma sequência;
  estado persiste entre chamadas.
- **Resultado:** `src/qwen4/delta_net.rs` (+ `delta_net/load.rs`,
  `delta_net/steps.rs`) e `src/qwen4/delta_cache.rs`, ligados ao
  `Qwen4Cache` (`reset` zera histórico e estado). `DeltaNetLayer::load` aceita
  `attn_qkv_gate` combinado ou `attn_qkv` + `attn_gate` e `ssm_beta_alpha`
  combinado ou separado; `forward_token`/`forward_batch` projetam QKVZ e
  beta/alpha, aplicam conv causal depthwise com histórico (SiLU),
  `l2_norm_heads` (igual a `build_gdn_l2_norm`), `beta = sigmoid`,
  `gate = softplus(alpha + ssm_dt) * ssm_a`, a recorrência transposta
  `M[j*head_dim+i] = S[i][j]` com decaimento `exp(gate)`, outer product e
  leitura `S·q / sqrt(head_dim)` (como `ggml_compute_forward_gated_delta_net`),
  a norma gated por cabeça (RMSNorm + gama `ssm_norm` × `sigmoid(z)`) e
  `ssm_out`. O cache não avança sozinho: use `advance`/`advance_by`. Testes:
  `tests/{delta,delta_ref}.rs` (fórmula de referência escalar independente
  em 7 tokens, lote vs incremental, chunking, reset, erros de entrada, cache
  incompatível, capacidade e pesos com forma inválida) e
  `tests/qwen4_delta.rs` (GGUF sintético: carga, forward, lote vs incremental,
  reset, capacidade). Opt-in `tests/qwen4_real.rs`
  (`executa_camada_delta_net_real_isolada`) carrega a camada 0 real e
  confirma saída finita e lote igual ao incremental (`1e-5`) — executado nos
  dois shards reais, assim como os testes da B2. Limitações: paridade
  numérica contra o llama.cpp segue para a B6; buffers de projeção são
  alocados por chamada; a camada foi ligada ao `Qwen4Model` na B5.

### Fase B4 — PLE n-grama e shard 2 (2–3 dias) — **concluída**

- `ple.rs`: hash de n-grama, gather IQ4_NL, key/value BF16, gate, norma,
  conv dilatada com histórico; só linhas necessárias lidas do shard 2.
- Critério: índices de hash iguais ao `llm_graph_input_qwen4exp_ple` do
  llama.cpp para sequências de teste (incluindo EOS e início de sequência);
  saída da camada PLE sintética igual à referência; medição de páginas
  tocadas do shard 2.
- **Resultado:** `src/qwen4/ple.rs` (+ `ple/hash.rs`, `ple/load.rs`,
  `ple/steps.rs`) e `src/qwen4/ple_cache.rs`, ligados ao `Qwen4Cache`
  (`reset` zera histórico e janela de tokens). O hash roda no host como em
  `llm_graph_input_qwen4exp_ple`: janela com o token atual e os
  `ngram_size - 1` anteriores, EOS ou predecessor ausente corta a janela,
  `mixed = xor ctx[j] * layer_multipliers[j]` e
  `linha = mixed % head_vocab_sizes[h] + head_offsets[h]`. A tabela
  `per_layer_token_embd.weight` vem do shard 2 como tensor quantizado
  compartilhado (sem cópia) e o gather usa `embedding_batch`. O forward faz
  `ple_key`/`ple_value`, norma agrupada da chave e da query, gate
  `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))` com `s = k·q / sqrt(n_embd)`,
  valor com o gate do fluxo, norma agrupada `ple_norm_conv`, conv causal
  depthwise dilatada (`kernel 4`, dilação `ngram_size`) com histórico no
  cache e SiLU, e devolve `hidden + gated + conv`. Testes: unitários
  `tests/{ple,ple_ref}.rs` (referência escalar independente em 6 tokens com
  recálculo do prefixo, hash conferido contra implementação independente
  incluindo EOS e início de sequência, lote vs incremental, lotes parciais,
  reset, erros de entrada/cache/capacidade e pesos inválidos; 5 testes) e
  integração `tests/qwen4_ple.rs` (GGUF sintético: carga, forward, lote vs
  incremental em `1e-5`, reset, capacidade). Opt-in `tests/qwen4_real.rs`
  (`executa_camada_ple_real_isolada`) carrega a camada 1 real com a tabela
  IQ4_NL de 11,52 GB do shard 2 e executa 3 tokens (com EOS) com saída
  finita — executado nos dois shards reais. Limitações: os índices de hash
  foram comparados a uma implementação de referência independente da mesma
  fórmula, não a uma execução do llama.cpp (não há ferramenta de dump no
  repositório); páginas tocadas do shard 2 não foram medidas (Windows);
  paridade numérica fica para a B6 e a camada foi ligada ao `Qwen4Model`
  na B5.

### Fase B5 — Integração runtime/CLI/tokenizer/template (2–3 dias) — **parcial**

- `model_dispatch`, `Runtime::open` com `GgufSet`, tokenizer `qwen4`
  (`qwen35` + `ignore_merges`), template fallback, prefill em lote (chunks),
  decode incremental.
- Critério: `lobster generate` no GGUF real gera o mesmo texto greedy que o
  llama.cpp para prompts fixos curtos; `lobster inspect`/`bench` funcionam com
  o primeiro shard.

**Resultado (parcial): tronco ligado ao `Qwen4Model`.**

- `qwen4/blocks.rs` carrega cada bloco do tronco: os dois mixers HC, a atenção
  escolhida por `attention.recurrent_layers` (QSA ou delta net) e a FFN MoE
  (`ffn_gate_inp`, pilhas `ffn_gate_exps`/`ffn_up_exps` em Q8_0 no sintético e
  Q5_K/IQ4_XS no real, mais o especialista compartilhado). Arquivos com FFN
  densa e com o tensor fundido `ffn_gate_up_exps` não são suportados.
- `qwen4/forward.rs` executa a ordem do `build_qwen4exp`: PLE (quando a camada
  é a declarada) → HC mix → atenção → HC combine → HC mix → MoE → HC combine,
  por camada, e a cabeça HC final. `forward_token`/`forward_tokens` avançam o
  cache uma posição por token; `Qwen4Workspace` é reutilizável
  (`forward_token_with`/`forward_tokens_with`).
- O lote é sequencial (um token por vez) e válido antes de consumir o cache;
  o caminho em chunks com atenções vetorizadas fica pendente.
- Testes: `tests/qwen4_model.rs` (carga do tronco com MoE, lote igual a token a
  token, reset, workspace, erros de vocabulário/lote/capacidade) e o teste real
  opt-in passou com dois tokens e logits no GGUF de dois shards (14 s).
- **Runtime e CLI ligados.** `Architecture::Qwen4` e `Qwen4Config::summary()`
  expõem o resumo comum; `model_dispatch` ganhou `Model::Qwen4` e
  `Cache::Qwen4` (o forward grava os logits do último token); `Runtime::open*`
  abre por `GgufSet` (`from_gguf_set*`) e aceita arquivo único ou shards;
  `generate`, `chat` e o servidor abrem o conjunto e leem o tokenizer do
  primeiro shard. `Qwen4Model::from_gguf` não usa pré-carga; embeddings
  externos (visão) não são suportados no Qwen4.
- **Tokenizer `qwen4`/`qwen35`.** `parse_pre` aceita `qwen35` e `qwen4`
  (este com `ignore_merges`, como o llama.cpp) e `PreTokenizer::Qwen35` porta
  o `unicode_split_qwen35` (letras com `\p{M}`, dígitos separados, pontuação
  sem marcas, contrações sem caixa); testes unitários em `pretok.rs` para
  marcas combinantes, dígitos, espaços, pontuação e contrações.
- **Execução real:** `lobster generate` no primeiro shard com
  `--prompt "The capital of France is" --max 4 --context 64 --threads 8`
  gerou `" Paris. The Eiff"`; `lobster chat` roda e responde, mas o fallback
  ChatML não reproduz o bloco ` thinking` do template Qwen4, então as
  respostas saem sem o bloco de raciocínio do template real. `inspect` já
  funcionava no primeiro shard.
- Pendente nesta fase: template Qwen4 completo (bloco de raciocínio, tools),
  prefill em chunks com atenções vetorizadas, paridade de texto greedy com o
  llama.cpp (critério de conclusão, também base da B6) e testes automatizados
  do dispatch sem depender do GGUF real.

### Fase B6 — Paridade, benchmark e desempenho (contínuo) — **parcial**

**Resultado (parcial): primeiro token greedy.**

- O binário de referência foi compilado do `vendor/llama.cpp` com o ambiente
  MSVC (`vcvars64.bat`): `cmake --build vendor/llama.cpp/build-bench-static
  --target llama-completion`. Neste vendor o CLI se chama `llama-completion`
  (não `llama-cli`). Ele não entra no motor; serve só de referência.
- Comando de comparação, com `temp 0`, `-ngl 0`, `-no-cnv` e
  `--no-display-prompt` no llama.cpp, e `--temp 0 --repeat-penalty 1.0` no
  Lobster. Atenção: o `lobster generate` usa amostragem por padrão
  (`temp 0.8`, `top_k 40`, `repeat_penalty 1.1`); sem `--temp 0` a comparação
  não vale.
- Prompt → primeiro token gerado, igual nos dois motores (5 de 5):
  `Hello` → `,`; `1+1=` → `2`; `O céu é` → ` o`;
  `def main():` → quebra de linha; `The capital of France is` → ` Paris`.
- Com 12 tokens, `The capital of France is` mantém os 4 primeiros tokens
  iguais (` Paris`, `.`, ` The`, ` capital`) e diverge no quinto: llama.cpp
  escreve ` of Spain is Madrid`, o Lobster escreve ` of Germany is Berlin`.
  A divergência é numérica ou de detalhe de camada e ainda não foi
  localizada; comparar logits posição a posição exige uma ferramenta de dump
  que o repositório não tem.

**Resultado (parcial): logits por posição (a divergência era quase empate).**

- O `llama-perplexity --save-all-logits FNAME` grava as log-probs por posição
  quantizadas em int8: cabeçalho `_logits_`, `n_ctx`, `n_vocab`, `n_chunk`, os tokens e, por
  posição, `nv = 2*((n_vocab+1)/2) + 4` valores `u16` (escala e mínimo em dois
  `f32`, depois os logits quantizados). Com `-c 32` ele avalia as posições 16
  a 30 do trecho.
- O teste opt-in `dump_logits_reais_por_posicao` (em `tests/qwen4_real.rs`)
  recebe `LOBSTER_QWEN4_TOKENS` (ids separados por vírgula) e
  `LOBSTER_QWEN4_FIRST`, roda o tronco real e imprime o top-5 de cada posição.
- Trecho de 32 tokens (`The capital of France is Paris. ...`) comparado nas
  posições 16–30: **14 de 15 posições com o mesmo top-1** e **conjuntos de
  top-4 iguais em todas**. A única troca é a posição 16, onde os dois motores
  disputam ` Italy` e ` Germany`: no llama.cpp a diferença é 0,016 nats e no
  Lobster 0,49 logit. Foi exatamente essa vizinhança que trocou o token na
  geração longa (`Spain`/`Germany`), então a divergência de texto é quase
  empate numérico, não uma camada errada.

**Resultado (parcial): benchmark comparado.**

- Ambiente: Intel Core i5-13400F, 63,8 GB de RAM, Windows, CPU apenas
  (`-ngl 0`), 4 threads nos dois motores, shard 1 de 23,66 GB mais o shard 2
  de 11,52 GB, Q4_K_M.
- llama.cpp (`llama-bench -p 16 -n 8 -t 4 -r 3`): prefill `21,82 ± 1,47` t/s,
  decode `7,43 ± 0,02` t/s.
- Lobster (`lobster bench --prompt 16 --gen 8 --context 256 --threads 4`, três
  execuções): prefill `1,47 / 1,55 / 1,52` t/s, decode `1,51 / 1,59 / 1,62`
  t/s, carga `0,192–0,199 s` (mmap, sem cópia).
- Memória residente do Lobster durante o decode: 12,38 GB amostrados com 24
  tokens gerados. Não é o pico e o `llama-bench` não foi amostrado da mesma
  forma; falta medir os dois do mesmo jeito.
- Leitura: o decode fica ~4,7× atrás e o prefill ~14× atrás. O prefill é
  sequencial no Lobster (um token por vez, sem atenção em lote), o que explica
  a maior parte da diferença; o decode é escalar e cabe vetorização e repack,
  como o plano prevê.
- `FASES.md` (nova seção Fase 11 e histórico), `README.md` e `FUTURO.md`
  atualizados com o estado do Qwen4.
- Falta aqui: amostragem de RSS nos dois motores do mesmo jeito.

**Resultado (parcial): kernels AVX2 de Q5_K e IQ4_XS e perfil por seção.**

- `simd_avx2/q5_k.rs` e `simd_avx2/iq4_xs.rs` portam os produtos Q5_K × Q8_K
  e IQ4_XS × Q8_K do llama.cpp (MIT) para AVX2/FMA. `use_q8k_kernel` inclui os
  dois formatos, então o decode passa a consumir blocos com ativação Q8_K em
  vez do `dot_blocks_f32` escalar.
- Correção: kernels comparados com a referência escalar em `q8k_ref`
  (`dot_q5_k_q8_k`, `dot_iq4_xs_q8_k`) com tolerância 1e-4; os testes de
  `mat_vec` contra o denso passaram a usar tolerância 2–3% nos formatos com
  ativação Q8_K, porque o erro de quantização da ativação se acumula sobre a
  soma dos módulos.
- Bug achado pelos testes: o caminho em lote de 4 tokens (`group4`) só aceita
  Q4_K/Q6_K e caía em `unreachable!` quando o Q5_K passou a preparar Q8_K. O
  filtro agora considera o formato e esses blocos usam uma linha por vez.
- Perfil opcional (`LOBSTER_QWEN4_PROFILE=1`) imprime por token o tempo de
  `embed`, `mix`, `attn`, `moe`, `ple` e `head`. Com 4 threads, um token do
  decode fica em ~310 ms: MoE ~180, atenção ~88, `mix` ~40, PLE ~2.
- Desempenho depois dos kernels (4 threads, mesmo comando de três execuções):
  prefill `2,79 / 3,08 / 3,16` t/s e decode `3,26 / 3,11 / 3,14` t/s — cerca
  de 2× o valor anterior, ainda ~2,4× abaixo do llama.cpp no decode.
- Próximo gargalo medido: os especialistas IQ4_XS têm 512×2048 = 1M de
  operações por matvec, abaixo do limiar de paralelização (3M), então o MoE
  inteiro roda em um fio. Agrupar as projeções de `gate`/`up` dos 8 experts
  num despacho do pool (`mat_vec_group`) é o caminho para usar os quatro fios.

**Resultado (parcial): gate/up agrupados e diagnóstico do resto.**

- `MoeLayer::forward` agora monta gate/up de todos os especialistas escolhidos
  (e do compartilhado) num único `mat_vec_group`; as saídas por especialista
  vivem em `MoeScratch::gate_used`/`up_used`/`act_used`. O `down` continua uma
  chamada por especialista, porque cada um tem entrada própria.
- Microbenchmark opt-in (`tests/moe_speed.rs`): 18 produtos IQ4_XS de
  512×2048 em 1 thread ficam em 0,052 ms por produto (20 GMAC/s) e o grupo de
  8 fica em 0,225 ms com 4 threads (37 GMAC/s). Ou seja, o kernel não é o
  problema: 24 produtos por camada custariam ~1,3 ms, mas a camada real gasta
  ~5 ms.
- `attn` decomposta: `qkv` ~9 ms, `index` ~1 ms, `acore` ~0,3 ms; os ~69 ms
  restantes são as 30 camadas delta net. `mix` fica em ~35 ms.
- Leituras de disco medidas com `Win32_Process.ReadTransferCount` durante o
  decode: 0 MB/s. O modelo está no cache de páginas, então o custo não é I/O.
- Desempenho depois do agrupamento (4 threads, `--prompt 16 --gen 8`):
  prefill 2,91–3,16 t/s e decode 3,12–3,36 t/s; numa janela mais calma o
  decode chegou a 3,83. A variação entre execuções é grande, então vale a
  faixa, não o melhor número.
- Próximos candidatos, em ordem de custo medido: MoE (~145 ms), delta net
  (~69 ms), `mix` (~35 ms). No MoE, agrupar também os `down` exige uma API de
  backend com entrada por produto (`mat_vec_many`); no delta net, o alvo é a
  cadeia de projeções com alocações por token.

**Resultado (parcial): grupo misto do MoE, downs agrupados e spin adaptativo.**

- **Causa do gate/up lento:** o `mat_vec_group` do backend CPU tem um caminho
  inteiro para Q8_0; quando o grupo tem algum Q8_0 mas não é todo Q8_0, ele cai
  no laço sequencial de `mat_vec` por produto (`backend.rs`). O gate/up dos 8
  especialistas escolhidos mais os 2 do compartilhado (Q8_0) formavam um grupo
  misto de 18 produtos, então tudo rodava em um fio só. O compartilhado agora
  sai num `mat_vec_group` próprio (todo Q8_0, usa o caminho inteiro Q8_0) e o
  grupo dos 16 roteados vira um despacho paralelo.
- **Downs agrupados:** cada `down` tem a própria entrada (a ativação SiLU do
  especialista), e o `mat_vec` de 512×2048 tem 1M de operações, abaixo do
  limiar de 3M; os 8 produtos rodavam em série. O contrato `Backend` ganhou
  `mat_vec_many` (implementação padrão sequencial); no CPU,
  `projection_group::eligible_many/execute_many` agrupa produtos com entrada
  própria num único despacho do pool, com blocos Q8_K por produto e o mesmo
  caminho de repack Q4_K. `MoeScratch::down_used` guarda as 8 saídas e o
  acúmulo ponderado continua na ordem dos especialistas escolhidos.
- **Spin do pool adaptativo:** `SpinPool` só gira (2 ms) por padrão quando
  `threads * 4 <= processadores lógicos`, deixando ao menos 3/4 das CPUs
  livres; `LOBSTER_POOL_SPIN_US` sobrepõe. Medido no Qwen4: com 2 ms fixos o
  decode cai de ~2,4 para ~1,2 tok/s em 6 threads e de ~2,1 para ~0,35 em 16
  (o padrão do CLI usa todos os lógicos); em 4 threads com núcleos livres o
  spin rende ~12% no prefill e ~20% no decode (5 rodadas intercaladas).
- **Desempenho (i5-13400F, 4 threads fixados em P-cores, prompt 16/gen 24,
  mediana de 3 rodadas intercaladas, spin adaptativo):** versão anterior
  (commit `4c65243`) `2,76` prefill / `3,31` decode tok/s; agora `3,91` /
  `4,55` tok/s (+42% prefill, +37% decode). Com
  `LOBSTER_POOL_SPIN_US=2000` nos dois lados: `3,20/3,96` → `3,92/4,38`. A
  variação entre janelas é grande, então vale a comparação intercalada.
- **Perfil por token (4 threads fixados, padrão adaptativo, mediana de 8
  tokens):** total `260,7 ms`; MoE `72,4` (roteador `3,3`, gate/up `47,4`,
  down `18,9`, compartilhado `2,9`); atenção `72,2`; `mix` `31,6`; PLE `1,7`.
  Na mesma janela, a versão anterior com o grupo misto media MoE `163,0`
  (gate/up `99,4`, down `55,5`): gate/up ~2,1× e down ~2,9× mais rápidos, e a
  MoE cai de ~34% para ~28% do token.
- **Micro opt-in (`tests/moe_layer_speed.rs`, down agora via `mat_vec_many`):**
  grupo de 8 `down` quente em 0,31 ms (IQ4_XS), 0,21 ms (Q4_K) e 0,38 ms
  (Q5_K), contra 0,80/0,65/0,84 ms em chamadas `mat_vec` separadas; gate/up de
  16 em 0,75/0,25/0,83 ms. O kernel IQ4_XS segue o mais lento (~13 GMAC/s
  contra ~38–49 de Q5_K/Q4_K), mas só 8 camadas o usam.
- **Validação:** novos testes em `tests/projection_group.rs` (produtos com
  entrada própria contra individuais, erro de forma e lista vazia),
  `pool_tests.rs` (regra do spin), `tests/moe_speed.rs` (especialistas frios,
  256 matrizes) e `tests/moe_layer_speed.rs`; geração greedy de 8 tokens
  idêntica à versão anterior no GGUF real; `cargo fmt --check`, clippy com
  `-D warnings` e `cargo test --workspace` passam.
- Próximos candidatos: atenção (delta net, ~72 ms), `mix` (~32 ms), kernel
  IQ4_XS e prefill em lote.

**Resultado (parcial): SIMD do token, pré-carga de pesos e empate no decode com o llama.cpp.**

- **Kernels SIMD do token** (`qwen4/simd.rs`, só `x86_64`, AVX2+FMA
  detectado em runtime com fallback escalar): recorrência delta net
  (`simd/delta.rs`), `exp` vetorizada (`simd/exp.rs`), normas e sigmoides das
  hyper-connections (`simd/hc.rs`: `grouped_rms_norm`, `sigmoid_mix`), conv +
  SiLU, normas por cabeça e L2 do SSM (`simd/ssm.rs`: `conv_silu`,
  `gated_norm_heads`, `l2_norm_heads`). Cada chamador despacha pela forma
  (`if forma ok && simd::available()`) e mantém a referência escalar; os
  testes comparam contra ela.
- **Pré-carga e fechamento do orçamento de repack:** `Qwen4Weights::linear_weights`
  lista os pesos lineares (cabeça de saída, HC, atenção/QSA, PLE, especialista
  compartilhado — sem os stacks de especialistas roteados) e
  `Qwen4Model::preload_weights` repassa ao backend;
  `CpuBackend::preload_linear_weights` repacka Q4_K/Q6_K/Q8_0 desses pesos e
  chama `budget.deny()`, então nenhum peso fora da lista é repackado (nem
  copiado) durante a inferência. Antes, sem pré-carga do Qwen4, os 2,2 GB de
  Q8_0 lineares e os Q4_K dos especialistas eram repackados sob demanda no
  meio do decode (MoE frio ~60 ms contra ~35 ms quente). `LOBSTER_Q4_K_REPACK=0`
  desliga só o repack Q4_K para A/B.
- **Especialistas Q4_K ficam no kernel bruto:** os 6,9 GB de Q4_K (48 tensores
  `gate`/`up` das camadas 8–31) não entram na pré-carga. Em pesos reais, o
  grupo de 16 com cache L3 quente mede 0,174 ms (bruto) contra 0,080 ms
  (repack), mas no decode real a diferença cai para ~1 ms/token (~0,9%),
  porque o trecho é limitado por banda; não compensa 6,9 GB de RAM e ~1–2 s de
  carga. O llama.cpp repacka Q4_K in-place na carga, sem cópia extra; o
  Lobster ainda não tem esse layout in-place.
- **Q4_K bruto × repack em pesos reais:** `mat_vec`/`mat_vec_group` sobre
  `blk.8.ffn_gate_exps.weight` concordam a ~3e-7 relativo (especialistas
  isolados e grupo de 16). No modelo completo, a camada 8 (primeira com Q4_K)
  difere só na ordem de soma: `sumsq` 254,19253280 contra 254,19253220
  (~1e-9 relativo) e `maxabs` idêntico até 10 dígitos; as 32 camadas seguintes
  amplificam isso até ~1e-1..1 no estado oculto. Por isso o teste opt-in de
  pré-carga não compara oculto/logits por magnitude: `q4k_real_bruto_vs_repack_concorda`
  mede a paridade no ponto certo e `preload_fecha_repack_sem_mudar_top1_reais`
  exige determinismo bit a bit de cada caminho e o mesmo top-1 nas 4 posições.
- **Bench `gen` e logits:** o `lobster bench` calcula logits depois de cada
  forward, inclusive o último; o `test_gen` do `llama-bench` também pede
  logits em todos os tokens gerados (`batch.add(..., true)`), então a
  comparação é justa e o bench não mudou.
- **Desempenho (i5-13400F — 10 núcleos, 16 lógicos, todos ativos; 63,8 GB de
  RAM; 4 threads fixados em P-cores, prompt 16/gen 24, 6 rodadas
  intercaladas):** Lobster decode `6,58` tok/s (6,09–7,69) contra llama.cpp
  `6,77` (5,81–7,30) — empate dentro do ruído da máquina (em outra janela,
  5 rodadas: 6,45–6,83 contra 6,12–6,14). Prefill `7,00` (5,73–7,57) contra
  `12,38` (10,85–13,72): o prefill do Qwen4 ainda é token a token, sem
  `mat_mul` em lote. Perfil quente por token (4 threads): total ~157 ms;
  atenção 56–58, `mix` 15, MoE 37 (roteador 3,2, gate/up 19,9, down 10,8,
  compartilhado 2,9), PLE 1,5, mais ~19 ms de logits fora do total medido.
- **Validação:** `cargo fmt --check`, clippy com `-D warnings`,
  `cargo test --workspace` (inclui `preload_fecha_repacks_tardios_fora_da_lista`
  em `lobster-core-cpu/tests/repack.rs` e `pre_carga_linear_inclui_so_o_compartilhado`
  em `moe/tests/small.rs`) e `cargo check --workspace --target aarch64-linux-android`
  passam; testes opt-in reais passam com `LOBSTER_QWEN4_SHARD1`.
- **Próximos candidatos:** prefill em lote do Qwen4 (maior lacuna), depois
  atenção (delta net/QSA ~58 ms) e `mix` (~15 ms); Q4_K in-place e melhor uso
  de banda nos kernels de decode são as alavancas para passar o llama.cpp.

**Resultado (parcial): prefill em lote no Qwen4.**

- `forward_tokens_with` passou a processar o lote em chunks de
  `LOBSTER_QWEN4_PREFILL_CHUNK` tokens (padrão 32; tokens restantes isolados
  usam o caminho por token, preservando o decode bit a bit) e chama
  `Qwen4Model::step_batch` (`qwen4/prefill.rs`), que atravessa o tronco com as
  operações em lote:
  - hyper-connections: `HcMixer::mix_batch` e `hc::combine_batch`
    (`qwen4/hc/batch.rs`) fazem as projeções `down`/`up` com `mat_mul` e
    mantêm norma agrupada, SiLU, gate e `combine` por token;
  - delta net: `DeltaNetLayer::forward_batch` projeta `qkvz`, `beta/alpha` e a
    saída com `mat_mul` (`qwen4/delta_net/batch.rs`); conv, normas, recorrência
    e norma com gate continuam por token, na ordem do lote;
  - PLE: `PleLayer::forward_batch` (`qwen4/ple/batch.rs`) usa `embedding_batch`
    e `mat_mul` em `key`/`value`;
  - QSA: `QsaLayer::forward_batch` (`qwen4/qsa/batch.rs`) usa `mat_mul` em
    Q/K/V, nas projeções do indexador e na saída; indexação e atenção seguem
    por token;
  - MoE: `MoeLayer::forward_batch` (`moe/batch.rs`, `MoeBatchScratch`) roda o
    roteador e o especialista compartilhado com `mat_mul` e agrupa os tokens
    por especialista escolhido, rodando `gate`/`up`/`down` com `mat_mul` sobre
    o grupo e somando a saída ponderada nas linhas dos tokens;
  - perfil: `profile::finish_batch` imprime a média por token do chunk.
- **Desempenho (2 rodadas intercaladas, prompt 16/gen 24, 4 threads fixados):**
  Lobster prefill `11,71` tok/s (11,23–12,19) contra llama.cpp `12,51`
  (12,32–12,70) — ~94% do llama.cpp, contra ~57% antes (~1,67× de ganho);
  decode `5,86` (5,24–6,48) contra `6,71` (6,51–6,91), com a rodada 1 do
  Lobster ruidosa (o empate de decode da etapa anterior segue dentro do ruído).
- **Perfil do chunk (16 tokens, média por token):** `mix` 6,1 ms, atenção
  9,6 ms, MoE 65,0 ms (roteador 0,56, gate/up 38,3, down 24,6, compartilhado
  0,71), PLE 0,28 ms, cabeça 0,03 ms; os temporizadores aninhados (qkv, index,
  acore, moe*) aparecem também no total impresso. No decode os mesmos campos
  são: `mix` ~16, atenção ~61, MoE ~48. A atenção em lote caiu ~5× porque as
  projeções das 30 camadas delta net e das 10 QSA deixaram de reler ~500 MB de
  pesos por token; o `mix` caiu ~2,5× pelo mesmo motivo.
- **Próxima etapa (MoE em lote):** o MoE em lote está *mais lento por token*
  que o decode (65 contra ~48 ms) apesar de agrupar 128 atribuições em ~35
  grupos por camada (medido: k=1 em ~15 grupos, máximo 12–16). O motivo é o
  tipo dos especialistas: `gate`/`up` das camadas 0–7 e 32–39 são `IQ4_XS` e
  `down` das camadas 0–31 é `Q5_K`, formatos que `ops_quant_batch_fill::
  for_each_row_chunk` não cobre com o kernel de 4 tokens (`q4_k_q8_k_group4`/
  `q6_k_q8_k_group4` só valem para Q4_K/Q6_K); nesses formatos o `mat_mul`
  cai em `dot_row_with` por token, relendo cada linha do peso `k` vezes e
  perdendo o ganho do agrupamento, além do custo de despacho por grupo. A
  alavanca seguinte é um kernel de múltiplos tokens para `Q5_K` e `IQ4_XS` ×
  `Q8_K` no `mat_mul` (ou juntar os grupos de k=1 em um `mat_vec_many`), que
  deve derrubar o MoE do prefill para perto do decode ou menos. Depois vêm o
  núcleo da atenção (delta net/QSA por token), o `mix` (~6 ms) e um teste real
  opt-in comparando o lote com o passo por token no modelo real.
- **Testes novos:** `qwen4/tests/hc_batch.rs`, `qwen4/tests/qsa_batch.rs` e
  `moe/tests/batch.rs` (lote contra por token nas três injeções HC, QSA denso e
  indexado em pedaços, MoE com e sem compartilhado, inclusive lote de 1 token e
  rejeições); os testes existentes de delta net e PLE em lote cobrem os novos
  caminhos, e `tests/qwen4_model.rs` continua com igualdade exata entre lote e
  token a token no GGUF sintético.
- **Validação:** `cargo fmt --all --check`, clippy com `-D warnings`,
  `cargo test --workspace` (98 binários de teste ok) e
  `cargo check --workspace --target aarch64-linux-android` passam.

**Regra de paridade adotada.** O dump do `llama-perplexity` guarda log-probs
quantizadas em int8 com passo de escala, então ele serve para ordenar tokens,
não para comparar valores ponto a ponto. Duas saídas contam como paridade se:

1. o top-1 coincide em pelo menos 90% das posições;
2. o conjunto de top-4 coincide em 100% das posições;
3. toda troca de top-1 acontece numa posição com margem menor que 1,0 logit
   no Lobster, ou seja, num quase empate.

No trecho medido: 14 de 15 posições no top-1 (93%), top-4 igual em todas e a
única troca com margem de 0,49 logit no Lobster, então a regra passa. O teste
opt-in `dump_logits_reais_por_posicao` imprime o top-5 por posição para a
revisão manual contra o dump do llama.cpp.

- Falta ainda: perfil por operação, amostragem de RSS nos dois motores do
  mesmo jeito e prefill em lote para comparar o `pp` com o do llama.cpp.
- Só depois: SIMD/repack de Q5_K/IQ4_XS, cache de especialistas, GPU, MTP
  (`nextn`), contexto longo, template completo.

## Testes e validação

- **Unitários sintéticos:** cada módulo (HC, delta net, QSA, indexer, PLE,
  MoE, sharding, IQ4) contra uma referência escalar escrita no teste, com
  tolerância explícita e documentada.
- **Integração real (opt-in):** carregar os dois shards, comparar último token
  greedy e top-k de logits com o llama.cpp em prompts fixos; medir memória
  residente e páginas do shard 2. Usar `llama-bench.exe` já compilado
  (`-m <shard1> -p 16 -n 8 -t 4 -ngl 0`) como referência de desempenho;
  confirmar primeiro que o llama.cpp carrega o split corretamente.
- **Erros:** shard ausente/corrompido, tensor faltando, metadados PLE/HC
  inválidos, tipos não suportados — sempre erro recuperável, sem panic.
- **Benchmarks instáveis** não entram como teste obrigatório de CI.

## Riscos e decisões

- **Complexidade da arquitetura:** implementar por blocos e validar cada um
  isoladamente; se a paridade final divergir, comparar tensores intermediários
  com uma cópia de depuração do código de referência (ferramenta externa, não
  faz parte do motor).
- **Indexador QSA:** a seleção depende do cache agrupado; validar primeiro com
  atenção densa e só então ativar a seleção. O llama.cpp usa operações
  fundidas (HC, conv 2D, top-k mask) que não são necessárias para a paridade
  numérica.
- **PLE:** tabela de 11,52 GB só no shard 2; depende da Fase A0 e do gather
  IQ4_NL; acessos aleatórios podem ficar dominados por I/O em disco frio —
  medir com cache quente antes de conclusões.
- **Q5_K/IQ4_XS:** o decode fica limitado por banda; medir antes de investir
  em kernels vetorizados.
- **Template:** Jinja completo (tools/thinking/mídia) é um subprojeto; o
  fallback cobre chat de texto simples.
- **Memória:** não repackar os 20,7 GB de especialistas na carga; nenhuma
  cópia total do modelo.
- **Regra do projeto:** nenhum código C/C++ no motor; `vendor/llama.cpp` serve
  só como referência de formato, fórmula e benchmark.
