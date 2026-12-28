# MoE, multi-shard e Qwen4 35B-A3B (`qwen4exp`)

Estado do suporte a MoE e à arquitetura Qwen4 35B-A3B no Lobster. O modelo
roda no GGUF real de dois shards em CPU, com paridade de logits dentro da
regra adotada e desempenho medido contra o llama.cpp. O que já foi
implementado é registrado de forma resumida; detalhe de código fica nos
módulos e testes citados.

A camada MTP (`nextn`, bloco 40) tem forward/draft especulativo implementado
(opt-in, ver seção própria abaixo). Fora do escopo inicial: multimodal, GPU,
contexto nativo de 1M tokens e template completo com tools/thinking/mídia.

## Arquivos e referência

| Item | Caminho | Tamanho |
| --- | --- | ---: |
| Shard 1 | `E:\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,66 GB |
| Shard 2 | `E:\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,52 GB |
| Total | | 35,18 GB (32,8 GiB) |
| Referência | `vendor/llama.cpp` commit `0fd7adf` | — |
| Fonte da arquitetura | `vendor/llama.cpp/src/models/qwen4exp.cpp`, `llama-memory-hybrid-idx.cpp` | — |

O llama.cpp serve só de referência de comportamento e benchmark; não entra
no motor. Máquina de medição: Intel Core i5-13400F, 63,8 GB de RAM, Windows.

## O modelo

- 41 blocos (40 do tronco + 1 MTP), `embedding_length` 2048, contexto
  nativo 1 048 576, vocabulário 248 320.
- **30 camadas lineares** (delta net) e **10 camadas completas** (atenção
  QSA com indexador, compressão 4), mais a camada MTP completa.
- **MoE em todas as camadas:** 256 especialistas, top-8 por token, FFN de
  especialista 512, mais especialista compartilhado com gate sigmoide.
  Especialistas somam ~20,7 GB.
- **Hyper-connections** em todas as camadas: 4 fluxos residuais, baixo rank
  256.
- **PLE por n-grama** só na camada 1: hash de n-gramas (n = 2 e 3, 16
  cabeças) sobre a tabela IQ4_NL de 11,52 GB que ocupa sozinha o shard 2;
  só as linhas necessárias são lidas.
- Atenção completa: GQA 16/2, cabeça 256, IMRoPE com seções `[11, 11, 10, 0]`,
  gate sigmoide por cabeça; indexador de 4 cabeças × 128 mantém os 512
  melhores blocos (2 048 células) mais a cauda incompleta.
- Tokenizer `gpt2` com pré-tokenizador `qwen4`/`qwen35` e
  `ignore_merges = true`.
- Tipos dos especialistas por camada: 0–7 gate/up IQ4_XS e down Q5_K;
  8–31 gate/up Q4_K e down Q5_K; 32–39 gate/up Q5_K e down Q6_K;
  MTP Q5_K/Q5_K. Bytes no shard 1: Q5_K 9,80 GB, Q4_K 7,25 GB, Q8_0
  2,40 GB, IQ4_XS 2,28 GB, Q6_K 1,76 GB; shard 2: IQ4_NL 11,52 GB.
- 912 tensores no total (911 no shard 1, 1 no shard 2).

## Implementado

- **A0 — Multi-shard:** `GgufSet` abre o primeiro shard, valida
  `split.no`/`split.count`, indexa os tensores de todos os shards e o
  `lobster inspect` mostra o conjunto.
- **A1 — Tipos quantizados:** IQ4_NL, IQ4_XS e Q5_K implementados em quant,
  tensor, carregador e kernels CPU, com testes contra referência escalar
  independente.
- **A2 — MoE genérico:** roteador, softmax estável, top-k com desempate por
  menor índice, renormalização, especialista compartilhado e pilhas de
  especialistas como fatias quantizadas sem cópia. Teste com 256/8 prova que
  só os 8 escolhidos são lidos.
- **B1 — Config e hyper-connections:** `Qwen4Config` com validação, mixers
  HC e esqueleto do modelo implementados e testados, inclusive carga real
  das 40 camadas.
- **B2 — Atenção completa e QSA:** caminhos denso e indexado implementados
  contra referência escalar independente; camada real executada.
- **B3 — Delta net:** recorrência, conv causal, normas e cache implementados;
  lote igual ao incremental nos testes, inclusive em camada real isolada.
- **B4 — PLE n-grama:** hash, gather IQ4_NL do shard 2, gate, norma agrupada
  e conv dilatada com histórico implementados e testados.
- **B5 — Integração:** tronco ligado ao `Qwen4Model` na ordem do
  `build_qwen4exp`; `Architecture::Qwen4`, `Model::Qwen4`/`Cache::Qwen4`,
  `Runtime::open*` por `GgufSet`, tokenizer `qwen4`/`qwen35`; `inspect`,
  `bench`, `generate`, `chat` e servidor aceitam o primeiro shard. O `chat`
  reconhece o template Qwen4 em texto puro com `reasoning_effort`
  (`xhigh`/`high`/`low`/`off`), `enable_thinking`, `preserve_thinking`,
  bloco `<think>` nas respostas/prompt de geração e renderização de `tools`,
  `tool_calls` e mensagens `tool`; o CLI `chat` aceita
  `--reasoning-effort`, `--enable-thinking` e `--preserve-thinking`; no
  servidor, a resposta do assistente separa `<think>` em `reasoning_content`
  e `<tool_call>` em `tool_calls`, tanto nas respostas JSON quanto no
  streaming SSE (com estado entre deltas); `logprobs`/`top_logprobs` também
  funcionam no streaming.
- **B6 — Paridade e desempenho (parcial):** kernels AVX2 de Q5_K/IQ4_XS,
  gate/up/down dos especialistas agrupados num despacho do pool
  (`mat_vec_group`/`mat_vec_many`), compartilhado fora do grupo misto, spin
  adaptativo do pool, SIMD do token (delta net, `exp`, HC, SSM), pré-carga
  dos pesos lineares com fechamento do orçamento de repack e prefill em lote
  em chunks com `mat_mul` (HC, delta net, PLE, QSA e MoE); kernels de 4
  tokens para Q4_K/Q5_K/Q6_K/IQ4_XS no `mat_mul` (bit a bit iguais ao kernel
  de um token); núcleo QSA vetorizado em AVX2 (atenção sobre células
  selecionadas e pontuação de blocos do indexador) e recorrência delta net
  processando duas linhas do estado por vez; `mat_mul_id` no contrato do
  backend para o MoE em lote (CPU quantiza o lote uma única vez e distribui
  as linhas de todos os especialistas no pool, sem gather por especialista;
  cobre K-quant e Q8_0, com fallback para F16/demais formatos), `mat_mul_group`
  para gate/up do especialista compartilhado em lote, com buffers
  reutilizados no `MoeBatchScratch` entre camadas; KV das camadas QSA e
  chaves cruas/agrupadas do indexador podem ser compactados em F16 com
  `LOBSTER_QWEN4_KV_F16=1` (opção; padrão F32); cache opcional de repack
  Q4_K dos especialistas roteados no decode com
  `LOBSTER_QWEN4_EXPERT_CACHE_MB=N` (padrão desligado; sem cópia total);
  bloco MTP (`nextn`) carregado e validado; chunk padrão
  do prefill em 128 tokens. No Qwen4 real (4 threads em P-cores, medição
  intercalada), o prefill ficou em ~20 tok/s no prompt 16 contra ~19 do
  llama.cpp e ~34,5–35,4 tok/s no prompt 128 contra ~35,8 (antes: ~12,9 e
  ~20,0 tok/s).
- **B7 — MTP (`nextn`):** forward do bloco MTP e draft especulativo greedy.
  O tronco passou a expor o `h_nextn` (residual HC antes da cabeça final) e o
  bloco MTP executa `eh_proj`/`enorm`/`hnorm` + QSA + MoE + HC com cache
  próprio (`Qwen4MtpCache`), reutilizando os kernels QSA/MoE do tronco. O
  runtime tem um laço especulativo opt-in (`LOBSTER_QWEN4_MTP=1`) que rascunha
  com o MTP, verifica o lote no tronco, desfaz tokens rejeitados via snapshot
  do estado recorrente e reprocessa o prefixo aceito. Ver seção "MTP" abaixo.

## Paridade

Comparação greedy com `temp 0` nos dois motores (o `lobster generate` usa
amostragem por padrão; sem `--temp 0` a comparação não vale):

- Primeiro token igual ao llama.cpp em **5 de 5 prompts**.
- Logits por posição num trecho de 32 tokens: **14 de 15 posições com o
  mesmo top-1** e conjuntos de top-4 iguais em todas. A única troca
  (`Italy`/`Germany`, que gerou a divergência `Spain`/`Germany` na geração
  longa) é quase empate numérico, não camada errada.

**Regra de paridade adotada:** duas saídas contam como paridade se o top-1
coincide em pelo menos 90% das posições, o conjunto de top-4 coincide em
100% e toda troca de top-1 acontece com margem menor que 1,0 logit no
Lobster. O trecho medido passa na regra. O teste opt-in
`dump_logits_reais_por_posicao` imprime o top-5 por posição para revisão
manual contra o dump do `llama-perplexity`.

## Desempenho medido

CPU apenas, 4 threads fixados em P-cores (máscara `0x55`), shards em `E:/`,
medição intercalada com o llama.cpp (`build-bench-static`, `0fd7adf`,
`-ngl 0`). A variação entre janelas é grande; vale a comparação intercalada,
não o melhor número isolado.

- **Prefill prompt 16 (última medição, pós `mat_mul_id` e chunk 128):**
  Lobster **19,9–20,5 tok/s** contra llama.cpp **18,7–19,7**.
- **Prefill prompt 128:** Lobster **34,5–35,4 tok/s** contra llama.cpp
  **35,8** (~96–99%).
- **Decode prompt 16/gen 24 (mesma janela):** Lobster **~6,7 tok/s** contra
  llama.cpp **~7,3**; em janela anterior ficou empatado dentro do ruído.
- **Perfil do prefill prompt 16 por token:** MoE **33,1 ms** (gate/up 18,3,
  down 12,5, roteador 0,5, compartilhado 0,7), atenção 9,1, `mix` 5,6,
  PLE 0,3.
- **Perfil quente do decode (medição anterior, perfil sem `mat_mul_id`):**
  total ~157 ms; atenção 56–58, MoE 37 (roteador 3,2, gate/up 19,9,
  down 10,8, compartilhado 2,9), `mix` 15, PLE 1,5, mais ~19 ms de logits
  fora do total medido.
- Carga por mmap sem cópia (~0,2 s); memória residente amostrada em
  12,38 GB durante o decode em medição anterior. Amostragem de pico de RSS
  no mesmo teste (`prompt 16`, `gen 8`, 4 threads em P-cores, amostra a cada
  100 ms, incluindo páginas residentes do mmap): Lobster **8,85 GB** contra
  **20,24 GB** do llama.cpp.
- Os 6,9 GB de Q4_K dos especialistas ficam no kernel bruto: repack ganharia
  ~1 ms/token (~0,9%) e custaria RAM e tempo de carga. O llama.cpp repacka
  Q4_K in-place; o Lobster ainda não tem esse layout.

## MTP (`nextn`)

O bloco MTP é um bloco completo (QSA + MoE + hyper-connections) mais
`eh_proj`/`enorm`/`hnorm` e a cabeça HC própria, usado para prever o token
seguinte a partir do residual do tronco. Implementação:

- **Tronco:** `forward_tokens_with_h_nextn` devolve, além do oculto, o
  `h_nextn` de cada token — o residual HC `[hc * n_embd]` antes da cabeça
  final, que é o que o llama.cpp expõe como `t_h_nextn`.
- **Bloco MTP:** `Qwen4Model::mtp_forward_token`/`mtp_forward_tokens` aplicam
  `enorm` no embedding do candidato, `hnorm` no `h_nextn`, concatenam,
  projetam com `eh_proj` por fluxo HC e rodam QSA + MoE + HC. O cache é o
  `Qwen4MtpCache` (só a camada QSA do MTP, sem delta net/PLE), com
  comprimento próprio para o rascunho avançar/recuar sem tocar o cache do
  tronco.
- **Runtime (opt-in):** `LOBSTER_QWEN4_MTP=1` ativa um laço especulativo
  greedy (só `temperature <= 0`/`top_k == 1` sem penalidades). O MTP rascunha
  até `LOBSTER_QWEN4_MTP_DRAFT` tokens (padrão 3), o tronco verifica o lote
  `[pendente, drafts...]`, e os aceitos são emitidos. Em rejeição parcial o
  estado recorrente do tronco é restaurado de um snapshot
  (`Qwen4RecurrentSnapshot`) e o prefixo aceito é reprocessado.
  `LOBSTER_QWEN4_MTP_STATS=1` imprime rodadas/rascunhos/aceitos;
  `LOBSTER_QWEN4_MTP_TRACE=1` detalha cada rodada.

**Validação:** testes sintéticos (`tests/qwen4_mtp.rs`: carga, determinismo,
lote == token a token, rollback recorrente, logits em lote) e paridade greedy
no GGUF real (`crates/lobster-llm-runtime/tests/qwen4_mtp.rs`, opt-in): o
caminho MTP bate o greedy normal e o greedy com logprobs.

**Limitações conhecidas:**

- **Paridade batch-vs-token:** a verificação usa o caminho em lote do tronco,
  mas o decode normal usa o caminho de token único. Os dois divergem
  numericamente (~1% no oculto, por quantização de ativações/ordem de
  acumulação), então o MTP pode trocar o top-1 em quase-empates (margem <
  ~0,5 logit) e a saída poder divergir do greedy normal a partir daí. Com
  rascunho 0 (verificação de 1 token) a paridade é exata.
- **Desempenho:** ainda não há benchmark intercalado contra o llama.cpp MTP.
  O rascunho exige um `matmul` de logits por token rascunhado e o MoE em lote
  nem sempre amortiza a leitura de pesos, então o ganho depende da taxa de
  aceitação; medir antes de afirmar ganho.

## Próximo

1. Revisar o perfil de prefill após o `mat_mul_id` e o chunk 128; o MoE
   caiu de ~60 para ~33 ms/token no prompt 16 e o prefill está ~96% do
   llama.cpp no prompt 128.
2. Revisar o perfil de decode após a vetorização do núcleo QSA e da delta
   net; o `mix` já é vetorizado e limitado pela banda dos pesos Q8_0.
3. Jinja arbitrário (tools/raciocínio do template Qwen4 em texto puro já
   validados no modelo real via servidor).
4. GPU híbrida (ativos na GPU, resto na CPU) e contexto longo (KV QSA e
   chaves do indexador em F16 e cache de repack de especialistas Q4_K opt-in
   já disponíveis; falta validar 1M).
5. MTP: benchmark intercalado do draft especulativo contra o llama.cpp e
   tratamento da paridade batch-vs-token (quase-empates podem divergir do
   greedy de token único; ver seção "MTP").

## Riscos e decisões

- **Sem C/C++ no motor:** `vendor/llama.cpp` é só referência de formato,
  fórmula e benchmark.
- **Memória:** não repackar os 20,7 GB de especialistas na carga; nenhuma
  cópia total do modelo. A tabela PLE de 11,52 GB é acessada por gather;
  em disco frio pode ser dominada por I/O — medir com cache quente.
- **Paridade:** cada bloco é validado contra referência escalar independente
  e o modelo completo contra o llama.cpp pela regra acima; divergência
  futura se investiga por logits posição a posição antes de caçar camada.
- **Template:** Jinja completo é um subprojeto; o fallback cobre chat de
  texto simples.
- **Testes:** unitários sintéticos por módulo, integração real opt-in com os
  dois shards, erros recuperáveis sem panic; benchmark instável não entra
  como teste obrigatório de CI.
