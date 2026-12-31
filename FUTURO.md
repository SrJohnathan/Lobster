# Features futuras

Roadmap de features e fases candidatas após a Fase 7 (concluída no escopo
inicial com `lobster-core-vulkan` e `lobster-core-wgpu`, ver
[FASES.md](FASES.md)). As seções abaixo registram o que vem depois e extensões
menores das fases já entregues.

## Status de partida

- Fases 0–4, 6 e 7 entregues no escopo inicial (Fase 4 parcial: NEON adiado
  com Android, repack e ajustes finos pendentes).
- Fase 5 (Android ARM64) adiada por decisão do usuário.
- Pendências da Fase 7: integração opcional dos backends GPU no runtime/CLI
  (CPU continua padrão/fallback), reutilização de buffers e pesos entre
  operações, benchmarks de inferência completa e validação em outros hardwares.
- Modelos suportados hoje: **Llama**, **Qwen2**, **Gemma 4 E2B** denso e
  **Qwen4 35B-A3B** (`qwen4exp`, MoE em dois shards, CPU), com forward
  incremental, prefill em lote, amostragem,
  streaming, templates de conversa (`RoleTags`/TinyLlama e `ChatMl`), CLI
  (`inspect`, `bench`, `generate`, `chat`) e servidor OpenAI-compatible.

## Visão geral das fases candidatas

| Fase | Feature | Depende de | Impacto | Esforço |
| --- | --- | --- | --- | --- |
| 8 | Gemma 4 (texto) | — | Alto (modelo novo) | Alto |
| 9 | Multimodal/mídias (`mtmd`, `mmproj`) | Fase 8 (para Gemma 4) | Alto | Muito alto |
| 10 | MTP / decodificação especulativa | Fase 8 (para Gemma 4) | Médio (desempenho) | Médio |
| 11 | MoE e modelos grandes multi-shard (ex.: Qwen4 35B-A3B) | — | Médio/alto | Alto |
| 12 | Reuso do Core para áudio/imagem generativos | — | Estratégico | Muito alto |

## Fase 8 — Gemma 4 (texto)

**Objetivo:** carregar e executar GGUF `general.architecture = "gemma4"` em
texto, com paridade numérica contra o llama.cpp e suporte a chat.

Arquivo local de referência (fora do repositório):
`E:\gemma-4-E2B-it-Q4_K_M.gguf` (2,9 GB).

Metadados observados:

- `gemma4.block_count = 35`, `gemma4.embedding_length = 1536`,
  `gemma4.context_length = 131072`;
- `gemma4.attention.head_count = 8`, `gemma4.attention.head_count_kv = 1`;
- `gemma4.feed_forward_length = array<int32>[35]` (FFN diferente por camada);
- `gemma4.rope.freq_base = 1000000`, `gemma4.rope.freq_base_swa = 10000`,
  `gemma4.rope.dimension_count = 512`, `gemma4.rope.dimension_count_swa = 256`;
- `gemma4.embedding_length_per_layer_input = 256`;
- 601 tensores, tokenizer `tokenizer.ggml.model = "gemma4"` e template de
  conversa Jinja extenso (ferramentas, `thinking`, `image`/`audio`/`video`,
  blocos `<|turn>...<turn|>`).

Escopo técnico:

- Configuração `Architecture::Gemma4` com todos os campos acima e validações;
- atenção híbrida (camadas full vs sliding window) e RoPE com duas
  configurações (base/dimensão distintas);
- FFN por camada e embeddings de entrada por camada (`per_layer_input`);
- normas/ativações específicas do Gemma 4 e eventuais *softcaps*/escalas de
  logits (conferir no `llama.cpp` antes de implementar);
- carregamento de pesos com nomes/layouts `gemma4` (possíveis tensores
  novos além de Q4_K/Q6_K/F32/F16);
- tokenizer `gemma4` em `lobster-llm-tokenizer`;
- template de conversa: suportar o template real do GGUF (provavelmente com
  `minijinja` ou subconjunto maior de Jinja) e o papel `model` do Gemma;
- testes sintéticos com referência independente + validação real com o GGUF
  acima (logits, top-1, greedy e chat).

Critérios de pronto:

- `lobster generate`/`chat`/`lobster-server` funcionam com o GGUF Gemma 4 E2B;
- paridade numérica definida e documentada contra llama.cpp;
- benchmark registrado (prefill/decode/carga) e `FASES.md`/`README.md`
  atualizados.

## Fase 9 — Multimodal / mídias (`mtmd`)

**Objetivo:** aceitar imagem e áudio no prompt, carregando um `mmproj`
(`architecture = "clip"`) e fundindo embeddings de mídia no LLM.

Arquivo local de referência: `E:\mmproj-F16-gemma.gguf` (940 MB,
`Gemma-4-E2B-It`).

Metadados observados:

- visão: `clip.vision.projector_type = "gemma4v"`, 16 blocos, embd 768, FFN
  3072, 12 heads, imagem 224×224, patch 16, projeção 1536, `image_mean`/`image_std`;
- áudio: `clip.audio.projector_type = "gemma4a"`, 12 blocos, embd 1024;
- 1411 tensores; o LLM correspondente usa placeholders `<|image|>`,
  `<|audio|>` e `<|video|>` no template.

Escopo técnico:

- leitura/carregamento de `mmproj` (visão e áudio) com `mmap` zero-copy quando
  possível;
- pré-processamento de imagem (decode, resize/crop, normalização, patches) e
  áudio (decode, resample, mel/espectrograma, chunks);
- operações novas no backend (convoluções/patch embedding, normas e atenção
  sem KV cache, projetor) e/ou kernels CPU/GPU dedicados;
- fusão dos embeddings de mídia na sequência do LLM e controle de posições;
- CLI (`--image`, `--audio`), servidor (content parts `image_url`/`input_audio`)
  e template com detecção de placeholders;
- validação com imagens/áudios de teste e comparação com llama.cpp `mtmd`.

Critérios de pronto:

- pergunta simples sobre uma imagem e um áudio de teste respondida
  corretamente pelo Gemma 4 E2B + mmproj;
- testes automatizados para pré-processamento e fusão; benchmark e memória
  registrados.

## Fase 10 — MTP / decodificação especulativa

**Objetivo:** usar o módulo MTP (`architecture = "gemma4-assistant"`) para
acelerar o decode mantendo a mesma distribuição/saída.

Arquivo local de referência: `E:\mtp-gemma-4-E2B-it.gguf` (94 MB).

Metadados observados:

- 4 camadas `nextn` (`nextn_predict_layers = 4`), embd 256 → saída 1536;
- tensores `nextn.pre_projection.weight` e `nextn.post_projection.weight`
  (Q8_0) e 49 tensores no total.

Escopo técnico:

- carregar as camadas MTP e rodar o rascunho multi-token;
- loop de verificação/aceitação com o modelo principal (mesmos logits para
  tokens aceitos);
- flag/CLI para ativar/desativar e métricas de tokens aceitos e tok/s;
- validação: saída greedy idêntica ao modo normal e ganho de desempenho
  medido.

## Fase 11 — MoE e modelos grandes multi-shard

**Objetivo:** suportar arquiteturas MoE (ex.: Qwen4 35B-A3B) e GGUF dividido
em vários shards.

Arquivos locais observados: `E:\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
e `...-00002-of-00002.gguf`. Plano detalhado (MoE, multi-shard e arquitetura
`qwen4exp`) em [docs/qwen4-moe.md](docs/qwen4-moe.md).

**Estado:** entregue no escopo inicial, em CPU, e com o caminho híbrido
Vulkan em andamento (F1–F6 de [docs/qwen4-moe.md](docs/qwen4-moe.md)). O
motor carrega os dois shards, executa o tronco completo (hyper-connections,
delta net, QSA, PLE e MoE), gera texto no arquivo real; `inspect`, `bench`,
`generate`, `chat` e servidor aceitam o primeiro shard. Template Qwen4,
prefill em lote por chunks, kernels vetorizados (Q8_0, Q5_K, IQ4_XS) e o
plano híbrido (delta net, HC, QSA, KV q4_0, roteador e especialista
compartilhado da MoE e cabeça na GPU, com oculto e logits idênticos bit a
bit ao CPU) já estão feitos; o decode híbrido está em ~17 tok/s (ctx 256,
meta da F5 de `docs/qwen4-moe.md` cumprida sem especialistas na VRAM). A F6
entregou o reuso do prefixo do último prompt de chat no servidor (sessão do
runtime com instantâneo e restauração do estado recorrente; o novo turno
processa só o sufixo), o teste de prefill em lote depois do decode no híbrido
e um teste opt-in de prefill parcial em contexto de 128k (pendente de execução
sem shards/GPU no ambiente). Resta:

- rodar a validação opt-in de contexto longo no Qwen4 real (shards + Vulkan) e
  a medição do decode em 128k;
- PLE e especialistas roteados da MoE no dispositivo Vulkan;
- pico de memória residente medido do mesmo jeito nos dois motores.

## Fase 12 — Reuso do Core para áudio/imagem generativos

**Objetivo:** preparar `lobster-core-*` para bibliotecas de geração de
imagem/áudio (difusão, vocoders etc.), não só inferência de LLM.

Estado atual: `core-tensor`, `core-quant`, `core-backend` e `core-cpu` não
dependem de GGUF/Llama/tokenizer, mas o contrato é centrado em transformer LLM
(`rope`, `attention` com KV cache `[n_kv, capacity, head_dim]`, `swiglu`,
`embedding`).

Escopo técnico:

- separar operações genéricas das específicas de transformer (ex.: traits ou
  módulos distintos);
- operações novas: `conv2d`, `GroupNorm`/`LayerNorm`, upsampling/interpolação,
  atenção sem KV cache, FFT/resample para áudio;
- dtypes/quantizações adicionais conforme os modelos-alvo;
- exemplos/testes de reuso fora de LLM antes de prometer API estável.

## Extensões transversais (menores, podem entrar a qualquer momento)

### Fase 4 — CPU/desempenho
- NEON (aarch64) validado em hardware ARM (junto com a Fase 5 adiada);
- repack Q4_K 8×8 concluído; repack `Q6_K_8` e otimizações de decode pendentes;
- kernels AVX2 dedicados para Q8_0/Q4_0;
- benchmarks em ambiente ocioso (o emulador Android em segundo plano adiciona
  ~2,4 núcleos de carga e grande variância);
- carga zero-copy para tensores densos F16/F32 (hoje só quantizados).

### Fase 6 — Runtime/servidor
- validação com GGUF Qwen2/Qwen2.5 real (o Qwen2 está validado só com modelo
  sintético + referência);
- `logprobs`/`top_logprobs` e beam search opcional;
- templates Jinja arbitrários (avaliar `minijinja` ou subconjunto maior);
- cache incremental entre turnos no `chat`/servidor;
- servidor: autenticação/chaves de API, limite de concorrência/fila,
  `stream_options.include_usage`, `n > 1`, teste e2e automatizado;
- template Gemma 4 (ferramentas/thinking) quando a Fase 8 existir.

### Fase 7 — Vulkan/WGPU (entregue no escopo inicial)
- `lobster-core-vulkan` e `lobster-core-wgpu` como crates independentes, com
  operações completas do contrato, testes contra o CPU e exemplos de benchmark
  de produto de matrizes; pendências em [FASES.md](FASES.md):
  - integrar backend GPU como opção explícita no runtime/CLI, mantendo o CPU
    como padrão e fallback;
  - reutilizar buffers/pesos e medir prefill/decode completos em GPU;
  - validar em outra GPU/driver e em hardware limitado;
  - especialização de shaders quantizados/atenção somente após perfilamento.

## Recursos locais para validação

Arquivos grandes ficam **fora do repositório** (não versionar):

| Caminho | Uso |
| --- | --- |
| `E:\gemma-4-E2B-it-Q4_K_M.gguf` | Fase 8 (texto) e base para Fase 9/10 |
| `E:\mmproj-F16-gemma.gguf` | Fase 9 (visão + áudio) |
| `E:\mtp-gemma-4-E2B-it.gguf` | Fase 10 (MTP) |
| `E:\Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` | Fase 11 (MoE/multi-shard) |
| `vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` | Regressão/benchmark atual |
| `E:\llm-local\models\hf_unsloth_rnj-1-instruct.Q4_K_S.gguf` | Candidato a teste extra |

## Critérios gerais para novas fases

- Testes unitários/de integração e, quando possível, paridade numérica com o
  llama.cpp; testes que dependem de hardware/modelo externo ficam opt-in
  (`#[ignore]`) e documentados.
- Benchmark registrado (carga, prefill, decode, memória) antes/depois.
- Arquivos de código preferencialmente abaixo de ~300 linhas.
- Atualizar `FASES.md`, `README.md` e este arquivo ao concluir cada fase.
- Nada de pesos/GGUF grandes versionados no Git.
