# MoE, multi-shard e Qwen4 35B-A3B (`qwen4exp`)

Estado do suporte a MoE e à arquitetura Qwen4 35B-A3B no Lobster. O modelo
roda no GGUF real de dois shards em CPU, com paridade de logits dentro da
regra adotada e desempenho medido contra o llama.cpp. O que já foi
implementado é registrado de forma resumida; detalhe de código fica nos
módulos e testes citados.

A camada MTP (`nextn`, bloco 40) tem forward/draft especulativo implementado
(opt-in, ver seção própria abaixo). Templates Jinja arbitrários são
renderizados com o `minijinja` (Rust puro) e o template real do Qwen4 é
validado contra o renderizador em texto puro. O cache híbrido de 1M tokens foi
validado em F16 (alocação e orçamento de memória). Fora do escopo inicial:
multimodal, GPU híbrida e mídia no template.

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
  funcionam no streaming. Templates Jinja arbitrários (fora dos atalhos
  reconhecidos) são renderizados pelo motor `minijinja` (ver seção "Template
  Jinja").
- **B6 — Paridade e desempenho (parcial):** kernels AVX2 de Q5_K/IQ4_XS,
  gate/up/down dos especialistas agrupados num despacho do pool
  (`mat_vec_group`/`mat_vec_many`), compartilhado fora do grupo misto, spin
  adaptativo do pool, SIMD do token (delta net, `exp`, HC, SSM), pré-carga
  dos pesos lineares com fechamento do orçamento de repack e prefill em lote
  em chunks com `mat_mul` (HC, delta net, PLE, QSA e MoE); kernels de 4
  tokens para Q4_K/Q5_K/Q6_K/IQ4_XS no `mat_mul` (Q5_K/Q6_K/IQ4_XS bit a bit
  iguais ao kernel de um token; Q4_K difere ~1e-6 e o Q6_K denso ~2e-7, só
  arredondamento — ver "MTP"); núcleo QSA vetorizado em AVX2 (atenção sobre células
  selecionadas e pontuação de blocos do indexador) e recorrência delta net
  processando duas linhas do estado por vez; `mat_mul_id` no contrato do
  backend para o MoE em lote (CPU quantiza o lote uma única vez e distribui
  as linhas de todos os especialistas no pool, sem gather por especialista;
  cobre K-quant e Q8_0, com fallback para F16/demais formatos; grupos com
  1–3 atribuições restantes por especialista são preenchidos até 4 e usam o
  kernel de 4 tokens, já que o custo por especialista é quase constante para
  k ≤ 4), `mat_mul_group` para gate/up do especialista compartilhado em lote,
  com buffers reutilizados no `MoeBatchScratch` entre camadas; KV das camadas QSA e
  chaves cruas/agrupadas do indexador podem ser compactados em F16 com
  `LOBSTER_QWEN4_KV_F16=1` (opção; padrão F32); cache opcional de repack
  Q4_K dos especialistas roteados no decode com
  `LOBSTER_QWEN4_EXPERT_CACHE_MB=N` (padrão desligado; sem cópia total);
  bloco MTP (`nextn`) carregado e validado; chunk padrão
  do prefill em 128 tokens. No Qwen4 real (4 threads em P-cores, medição
  intercalada), o prefill ficou em ~18,3–18,9 tok/s no prompt 16 contra
  ~19,0–19,2 do llama.cpp e ~31,6–33,3 tok/s no prompt 128 contra
  ~32,9–34,0 (antes: ~12,9 e ~20,0 tok/s); o decode ficou em ~5,8–6,3 tok/s
  contra ~6,2–6,8 (ver "Desempenho medido").
- **B7 — MTP (`nextn`):** forward do bloco MTP e draft especulativo greedy.
  O tronco passou a expor o `h_nextn` (residual HC antes da cabeça final) e o
  bloco MTP executa `eh_proj`/`enorm`/`hnorm` + QSA + MoE + HC com cache
  próprio (`Qwen4MtpCache`), reutilizando os kernels QSA/MoE do tronco. O
  runtime tem um laço especulativo opt-in (`LOBSTER_QWEN4_MTP=1`) que rascunha
  com o MTP, verifica o lote no tronco, desfaz tokens rejeitados via snapshot
  do estado recorrente e reprocessa o prefixo aceito. Rascunho padrão 1 (ver
  seção "MTP" abaixo).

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
`-ngl 0`). A variação entre janelas é grande (a máquina recebeu picos de
carga externa durante as medições); vale a comparação intercalada e a
mediana, não o melhor número isolado.

- **Prefill prompt 16 (4 rodadas intercaladas, pós `mat_mul_id` com
  preenchimento de cauda e chunk 128):** Lobster **18,3–18,9 tok/s**
  (mediana 17,6 com uma rodada de pico externo em 7,1) contra llama.cpp
  **19,0–19,2** (~96% nas rodadas válidas).
- **Prefill prompt 128:** Lobster **31,6–33,3 tok/s** contra llama.cpp
  **32,9–34,0** (mediana 31,7 contra 33,3, ~95%).
- **Decode prompt 16/gen 32 (mesma janela):** Lobster **5,8–6,3 tok/s**
  contra llama.cpp **6,2–6,8** (~91%).
- **Perfil do prefill prompt 128 (por token):** total ~46–50 ms; `mix`
  4,8–5,3, atenção 8,4–9,5 (qkv 0,65–0,74, indexador 0,04, núcleo 0,36–0,40),
  MoE 16,0–17,0 (roteador 0,43, gate/up 8,9–9,3, down 5,8–6,1, compartilhado
  0,6), PLE 0,3, cabeça 0,03.
- **Perfil do decode (prompt 16, perfil ligado):** total 189–259 ms por token
  (ruído da janela); `mix` 17–20, atenção 61–64 (qkv 8–9, indexador 1,3–2,0,
  núcleo 0,2; os ~50 ms restantes são as projeções densas Q8_0 da delta net,
  ~1,2 GB em 30 camadas), MoE 50–70 (roteador 3,8–4,5, gate/up 28–39, down
  15–24, compartilhado 3), PLE 1,6, cabeça 0,2; os logits (`output.weight`
  Q8_0, ~540 MB) ficam fora do perfil e somam ~20–25 ms. O decode é limitado
  por banda: ~1,77 GB de pesos densos Q8_0 + ~0,57 GB de especialistas por
  token.
- **Cache de repack Q4_K dos especialistas (A/B intercalado, 2 rodadas):**
  `LOBSTER_QWEN4_EXPERT_CACHE_MB=8192` não alterou o decode (5,84/5,85 sem
  cache contra 5,84/5,65 com cache) nem a carga (~0,79 s); continua opt-in
  desligado.
- Carga por mmap sem cópia (~0,2 s); memória residente amostrada em
  12,38 GB durante o decode em medição anterior. Amostragem de pico de RSS
  no mesmo teste (`prompt 16`, `gen 8`, 4 threads em P-cores, amostra a cada
  100 ms, incluindo páginas residentes do mmap): Lobster **8,85 GB** contra
  **20,24 GB** do llama.cpp.
- Os 6,9 GB de Q4_K dos especialistas ficam no kernel bruto: repack ganharia
  ~1 ms/token (~0,9%) e custaria RAM e tempo de carga. O llama.cpp repacka
  Q4_K in-place; o Lobster ainda não tem esse layout.

## Template Jinja

- **Motor:** `crates/lobster-llm-runtime/src/chat_jinja.rs` usa o `minijinja`
  (Rust puro, com `serde`, `json` e `preserve_order`); nenhuma dependência
  compila C/C++. `render_jinja(template, messages, add_generation_prompt,
  options)` renderiza o texto de `tokenizer.chat_template`.
- **Contexto:** `messages` (com `role`, `content`, `reasoning_content`,
  `tool_calls` e `tool_call_id`), `tools`, `add_generation_prompt`,
  `enable_thinking`, `reasoning_effort` e `preserve_thinking`, como no
  llama.cpp/Hugging Face. Dicionários são um objeto ordenado com o método
  `.get(chave, padrão)` do Python, usado pelo template Qwen4; argumentos de
  ferramenta preservam a ordem de inserção.
- **Compatibilidade:** tags `{% generation %}`/`{% endgeneration %}` são
  removidas antes de compilar (não afetam o texto); `raise_exception` é uma
  função do ambiente e vira erro de renderização; template que não compila é
  rejeitado na detecção.
- **Integração:** `ChatTemplate::Jinja(String)` é o destino para templates
  fora dos atalhos (Llama, ChatML, Gemma 4, Qwen4 em texto puro), com tools,
  raciocínio, macros, `namespace()` e ordenação de resultados de ferramenta.
  O caminho Qwen4 em texto puro continua sendo usado para o chat simples.
- **Validação:** `tests/qwen4_jinja.rs` (opt-in, shard real) compara o
  template real do GGUF com o renderizador manual em texto simples, esforço,
  thinking desligado, `preserve_thinking`, tools/chamadas/resultados e
  conflitos de opções; a única diferença é o JSON de tools (o Jinja preserva
  a ordem de inserção e usa o espaçamento padrão do Python, como o Jinja do
  llama.cpp; o teste compara o JSON semanticamente) e o caso de resultados de
  ferramenta fora de ordem, que só o Jinja ordena.

## Contexto longo (1M)

- `qwen4exp.context_length` é 1 048 576. O cache híbrido aloca KV e chaves do
  indexador só nas 10 camadas QSA do tronco: **46,25 KiB/token** em F32 e
  **23,12 KiB/token** em F16 (`LOBSTER_QWEN4_KV_F16=1`).
- Em 1M de posições: **46,2 GiB** em F32 e **23,1 GiB** em F16. O teste
  opt-in `tests/qwen4_contexto_longo.rs` aloca o cache de 1M em F16 com
  sucesso (~5,8 s) e confere capacidade e comprimento inicial. Com ~8,9 GB de
  pesos residentes, 1M só é viável em F16 numa máquina de 64 GB.
- O prefill completo de 1M a ~32 tok/s levaria ~9 h e não foi executado; a
  validação é de orçamento/alocação. No decode a 1M, o indexador pontua
  262 144 blocos × 128 por camada QSA (~670 MB extras por token em F16), o
  que deve reduzir bastante a taxa de decode; medir num contexto longo real
  fica para quando houver um teste de prefill parcial.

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
  até `LOBSTER_QWEN4_MTP_DRAFT` tokens (padrão 1), o tronco verifica o lote
  `[pendente, drafts...]`, e os aceitos são emitidos. Em rejeição parcial o
  estado recorrente do tronco é restaurado de um snapshot
  (`Qwen4RecurrentSnapshot`) e o prefixo aceito é reprocessado.
  `LOBSTER_QWEN4_MTP_STATS=1` imprime rodadas/rascunhos/aceitos;
  `LOBSTER_QWEN4_MTP_TRACE=1` detalha cada rodada.

**Validação:** testes sintéticos (`tests/qwen4_mtp.rs`: carga, determinismo,
lote == token a token, rollback recorrente, logits em lote) e paridade greedy
no GGUF real (`crates/lobster-llm-runtime/tests/qwen4_mtp.rs`, opt-in): o
caminho MTP bate o greedy normal e o greedy com logprobs.

**Paridade batch-vs-token:** o diagnóstico camada a camada no GGUF real
(`qwen4::tests::paridade_real`, opt-in) mostra delta net, QSA, PLE, `mix`,
`combine` e logits em lote bit a bit iguais aos do token único; a divergência
começa em arredondamento de ~1e-7 nas projeções em lote (`mat_mul_id` Q4_K
difere ~1e-6 do kernel de um token e `mat_mul` Q6_K ~2e-7) e é amplificada
pela dinâmica do tronco: 5,96e-8 na camada 0, 1,1e-4 na camada 3, 2e-3 na
camada 4 e ~1e-1 no oculto ao fim das 40 camadas. Não é erro de camada; por
isso o teste greedy com prompt `[1,2,3,4]` e 16 tokens coincide com o greedy
normal, mas quase-empates podem trocar o top-1 e divergir a partir daí. Com
rascunho 0 (verificação de 1 token) a paridade é exata.

**Desempenho:** benchmark intercalado em CPU (4 threads em P-cores, 48
tokens greedy, prompt "Explain in one short sentence why the sky is blue."):

- **Lobster** (`examples/bench_qwen4_mtp`, mesmo processo alternando off/MTP):
  rascunho 1: off 6,18/6,89 contra MTP 6,56/6,83 tok/s (aceitação 20/28 =
  71%); rascunho 2: off 6,42/7,02 contra 6,52/7,05 (28/42 = 67%); rascunho 3:
  off 6,11 contra 4,87 tok/s (29/60 = 48%). Rascunho 1–2 fica dentro do
  ruído; rascunho 3 perde ~20% porque cada rascunho paga a projeção de logits
  (~540 MB de `output.weight` Q8_0) e a aceitação cai. O padrão passou a ser
  rascunho 1.
- **llama.cpp** (`llama-cli` do build `llama-nmake`, `--spec-type
  draft-mtp`, `--spec-draft-n-max` 1..3, `--ignore-eos`): aceitação 62,5%
  (20/32 rascunhos, média de 2,82 tokens/rodada) no padrão 3; geração caiu
  de 3,4–6,0 tok/s sem MTP para 3,0–3,4 (rascunho 1), 3,0 (rascunho 2) e
  2,3–3,1 (rascunho 3). O `llama-cli` mede mais lento que o `llama-bench` no
  mesmo build (tg32 6,43 tok/s), então o número absoluto não é comparável ao
  `lobster bench`, só o efeito relativo do MTP.
- **Conclusão:** em CPU o MTP não traz ganho consistente para este modelo em
  nenhum dos dois motores; o custo de logits por rascunho domina o ganho de
  aceitação. Um ganho real exigiria rascunho mais barato (logits
  compartilhados) ou GPU.

## Próximo

1. GPU híbrida (ativos na GPU, resto na CPU): não iniciada. Os backends
   Vulkan/WGPU não implementam `mat_vec_group`, `mat_vec_many`, `mat_mul_id`
   nem as operações específicas do Qwen4 (HC, delta net, QSA indexador, PLE);
   é um projeto separado, não um ajuste do caminho atual.
2. Decode limitado por banda (~2,3 GB de pesos por token): ganho exigiria
   formato mais compacto/repack dos especialistas ou GPU; o prefill já está
   em ~95–96% do llama.cpp.
3. MTP: com rascunho 1–2 fica dentro do ruído; só revisitar com rascunho mais
   barato (logits compartilhados) ou GPU.

## Riscos e decisões

- **Sem C/C++ no motor:** `vendor/llama.cpp` é só referência de formato,
  fórmula e benchmark.
- **Memória:** não repackar os 20,7 GB de especialistas na carga; nenhuma
  cópia total do modelo. A tabela PLE de 11,52 GB é acessada por gather;
  em disco frio pode ser dominada por I/O — medir com cache quente.
- **Paridade:** cada bloco é validado contra referência escalar independente
  e o modelo completo contra o llama.cpp pela regra acima; divergência
  futura se investiga por logits posição a posição antes de caçar camada.
- **Template:** Jinja arbitrário via `minijinja` (Rust puro); o renderizador
  Qwen4 em texto puro continua para o caminho simples e é conferido contra o
  template real nos testes.
- **Testes:** unitários sintéticos por módulo, integração real opt-in com os
  dois shards, erros recuperáveis sem panic; benchmark instável não entra
  como teste obrigatório de CI.
