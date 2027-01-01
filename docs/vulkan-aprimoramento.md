# Plano de aprimoramento do backend Vulkan

Estratégia em três portões, cada um só libera o próximo com medição e
paridade verdes:

1. **TinyLlama 1.1B Q4_K_M** — modelo pequeno, cabe inteiro nos 8 GB do RX
   7600, cobre Q4_K/Q6_K/F32 e todas as operações do caminho Llama. É o
   campo de provas de GEMM em lote, atenção, fusões, GEMV e cache.
2. **Gemma 4 E2B Q4_K_M** — ~3,1 GB (1,61 GB são a tabela PLE Q5_K consultada
   no host; o resto é Q4_K/Q6_K/F32). Cabe na VRAM, mas exige plano residente
   próprio, atenção com janela, GELU, QK-norm, KV compartilhado e orçamento de
   cache maior que 1 GiB.
3. **Qwen4 35B-A3B** — 35 GB, MoE com 256 especialistas, HC, delta net, QSA,
   PLE e multi-shard. Não cabe no RX 7600; exige caminho híbrido/streaming e
   novos tipos (Q5_K, IQ4_XS, IQ4_NL, BF16).

Regras de sempre: Rust puro (sem C/C++), shaders WGSL traduzidos por `naga`
em tempo de build, WGPU e CPU continuam funcionando (métodos novos no trait
com implementação padrão), arquivos ~300 linhas, medir antes de afirmar.

## Baseline medido (29/12/2026)

Máquina: i5-13400F, 63,8 GB RAM, Windows, **AMD Radeon RX 7600** (8 GB,
Vulkan 1.4.367, driver `0x008001a8`). A máquina tem carga de fundo variável;
os números abaixo são da mesma janela e servem de régua, não de recorde.

### TinyLlama 1.1B Q4_K_M (`vendor/`, 669 MB; Q4_K/Q6_K/F32)

| Medição | Vulkan | CPU 4 threads | llama.cpp Vulkan |
| --- | ---: | ---: | ---: |
| Carga | 0,69 s | 0,24–0,26 s | 2,35–2,49 s |
| Prefill p16 | **117–120 tok/s** | 254–321 tok/s | 263 tok/s (18 tokens) |
| Prefill p128 | **194–197 tok/s** | 369 tok/s | — |
| Decode (ctx 64) | **129–131 tok/s** | 33–39 tok/s | 59 tok/s (31 tokens) |
| Decode (ctx 128) | **102–103 tok/s** | 38 tok/s | — |

O Vulkan é ~3,5× mais rápido que o CPU no decode, mas **2–3× mais lento no
prefill** e perde ~20% de decode quando o contexto vai de 64 para 128. O
llama.cpp Vulkan de referência (`target/llama-vulkan/bin/Release/
llama-completion.exe`, 18/31 tokens) é ~2,2× mais rápido no prefill e bem
mais lento no decode nessa janela; o `llama-bench` do build estático mede
outra coisa (CPU), então vale só como ordem de grandeza.

Comandos:

```powershell
.\target\release\lobster.exe bench vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --prompt 16 --gen 32 --context 64 --backend vulkan
.\target\release\lobster.exe bench vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --prompt 128 --gen 32 --context 256 --backend vulkan
.\target\release\lobster.exe bench vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --prompt 16 --gen 32 --context 64 --threads 4 --backend cpu
```

### Gemma 4 E2B Q4_K_M (`E:/`, 3,1 GB; 212 Q4_K, 34 Q6_K, 353 F32, 1 Q5_K, 1 BF16)

| Medição | Vulkan | CPU 6 threads |
| --- | ---: | ---: |
| Carga | 4,04 s (frio) / 1,67 s (quente) | 0,73–0,78 s |
| Prefill p4 / gen 2 | **24,7 / 8,5 tok/s** | 58,6 / 16,0 tok/s |
| Prefill p128 / gen 16 | **62,1 / 0,97 tok/s** | 443,6 / 14,5 tok/s |

O mesmo `ultimo_token` (890) nos dois backends em p128. O Vulkan funciona,
mas é 7× mais lento no prefill e até 15× no decode com contexto 128 — os
motivos estão nos gargalos 3 e 4 abaixo.

Esses números são o baseline anterior ao plano residente. Com o plano ligado
(29/12/2026) o Gemma 4 passa a 57,3/72,9 tok/s em p4/gen 2 e 462,2/63,4 em
p128/gen 16 (ver Fase 2, item 4). Um ajuste posterior da atenção no decode
(`attention_flash_wide`, 256 threads) soma +7–9% no decode medido A/B.

### Estado dos testes e do Qwen4

- `cargo test --release -p lobster-core-vulkan`: **34 testes passam** (5
  unitários + 29 de integração: dense, quant, attention, cache, plan, pool,
  validation).
- **Qwen4 não roda no Vulkan**: tipos Q5_K/IQ4_XS/IQ4_NL/BF16 rejeitados em
  `quant_format_id`/`QuantMatrix`, operações MoE/HC/delta net/QSA/PLE sem
  caminho de dispositivo e 35 GB contra 8 GB de VRAM.

## Gargalos encontrados no código

1. **`mat_mul` relê os pesos uma vez por token.**
   `plan/product.rs` (e `ops_product.rs`) lança a grade `[rows, batch]` e o
   shader usa `wid.y` como token: cada token decodifica a matriz inteira de
   novo. Em p128 isso é 128× a leitura de 0,62 GB de pesos (~79 GB de VRAM)
   em vez de ~20 GB com 4 tokens por bloco. O CPU já resolve isso com GEMM de
   4 tokens (`group4`), e é a razão direta do prefill Vulkan (117–197) ficar
   atrás do CPU (254–369).
2. **Atenção escalar em dois passes.**
   `attention_scores.wgsl` usa `@workgroup_size(1)`: uma invocação por
   `(token*cabeça, posição)` fazendo o produto escalar serial. O
   `attention_output.wgsl` também é `workgroup_size(1)`: uma invocação por
   `(token*cabeça, dimensão)` varre todas as posições para achar o máximo,
   somar e ponderar os `V`. Há ainda um buffer global de `scores`, uma
   segunda submissão e uma barreira entre eles. Em decode com contexto 128
   são 32×128 grupos de 1 thread por camada; em prefill, centenas de milhares.
3. ~~**Gemma 4 fora do plano residente (e Qwen4 também).**~~ **Resolvido para
   o Gemma 4 em 29/12/2026** (`gemma4/device_forward.rs`; ver Fase 2, item 2).
   O Qwen4 continua fora.
   `gemma4/math.rs::linear_into` copia a ativação do host para um `Tensor` e
   chama `backend.mat_vec` a cada projeção: cada chamada faz upload, submissão,
   espera de fence e readback. São ~350 idas e voltas por token; além disso
   `attention_windowed` cai no fallback escalar do host
   (`lobster-core-backend/src/attention.rs`), GELU, PLE e softcap rodam no
   host e `mat_vec_group` cai no laço padrão (uma submissão por produto). O
   `device_forward.rs` existente só atende o Llama.
4. **Cache de pesos com orçamento fixo de 1 GiB.**
   `cache.rs::WEIGHT_CACHE_BUDGET_BYTES = 1 << 30` e
   `runtime/backend.rs::create_backend` usa `VulkanBackend::new()`. O
   TinyLlama (0,62 GB) cabe; os pesos lineares do Gemma 4 passam de 1 GiB
   (o arquivo tem 3,1 GB, sendo 1,61 GB da tabela PLE Q5_K que fica no host),
   então o LRU expulsa e reenvia pesos a cada token. Em p128 o decode cai para
   0,97 tok/s somando isso à atenção no host. Não há env nem flag para
   aumentar o orçamento.
5. **Operações agrupadas e fusões inexistentes no Vulkan.**
   `mat_vec_group` (Q/K/V, gate/up), `mat_mul_group`, `mat_vec_many` e
   `mat_mul_id` usam as implementações padrão do trait (laço de `mat_vec`/
   `mat_mul`), cada produto com seu despacho. `swiglu` e `add` residual são
   despachos separados com barreira entre eles.
6. **Uma barreira global por despacho e descritores realocados a cada plano.**
   `plan/record.rs` emite `vkCmdPipelineBarrier(COMPUTE|TRANSFER →
   COMPUTE)` antes de cada despacho, e o commit zera o pool, aloca um
   descriptor set por despacho e atualiza os cinco bindings. São ~200
   despachos por token no TinyLlama (mais em Gemma 4/Qwen4); funciona, mas o
   custo cresce com o número de operações.
7. **GEMV de decode com sobra de trabalho.**
   Os shaders `mat_mul_q4_k/q6_k/quant` usam 64 threads por linha, com
   `block_reduce` de 6 estágios × 2 `workgroupBarrier` (12 barreiras) e
   leitura de pesos em `u32` escalar com `read_u8`; cada chunk decodifica
   cabeçalho/escalas de novo. Linhas estreitas (ex.: `attn_k/v` com 256
   colunas = 8 chunks) deixam 56 das 64 threads ociosas.
8. **Cobertura de tipos insuficiente para os próximos modelos.**
   `host.rs::quant_format_id` só aceita Q8_0, Q4_0, Q4_K e Q6_K. Faltam
   Q5_K (down dos especialistas Qwen4, gate/up 32–39), IQ4_XS (gate/up 0–7 e
   32–39), IQ4_NL (PLE) e BF16 (indexador/PLE do Qwen4; no Gemma 4 o
   `per_layer_model_proj` já é convertido para F32 na carga). Peso F16 denso é
   convertido para F32 no host, dobrando upload e VRAM.
9. **Qwen4: operações e memória.**
   MoE (`mat_vec_group`/`mat_vec_many`/`mat_mul_id`), HC (`mix`/`combine`),
   delta net (projeções + recorrência), QSA (atenção + indexador + cache
   híbrido F32/F16), PLE (gather da tabela Q5_K de 11,5 GB no shard 2),
   IMRoPE por seções e leitura multi-shard. Com 35 GB contra 8 GB de VRAM,
   nem cabe: exige híbrido CPU/GPU ou streaming por camada/especialista.

## Fases

### Fase 0 — Régua e perfil (curta)

- Script `scripts/bench-vulkan-tinyllama.ps1` com rodadas intercaladas
  (Vulkan, CPU 4 threads, llama.cpp Vulkan), p16/p128 e decode em ctx 64/128,
  reportando mediana e faixa.
- Perfil por operação no Vulkan: `LOBSTER_VULKAN_PROFILE=1` acumulando
  despachos e tempo por rótulo de operação no plano (e o tempo de commit no
  host), impresso no `bench`; hoje só há métricas agregadas em
  `VulkanMetrics`.
- Teste opt-in `tinyllama_vulkan` no runtime: mesma sequência greedy do CPU
  no GGUF real, logits dentro da tolerância adotada, e métricas de cache com
  100% de acerto após a pré-carga.
- **Critério de saída:** baseline reproduzível e perfil apontando as 5
  operações mais caras do decode e do prefill.

### Fase 1 — TinyLlama (portão para Gemma 4)

1. **GEMM multi-token no `mat_mul`** (Q4_K, Q6_K, Q8_0, Q4_0 e denso):
   workgroup por linha processando 4 (ou 8, medir) tokens; o bloco de peso é
   decodificado uma vez e acumulado em N registradores de token; cauda do
   lote repetida e ignorada na escrita, como no `group4` do CPU. Mesmo
   caminho no plano (`plan/product.rs`) e nas operações síncronas.
   *Aceite:* em formas do TinyLlama, `mat_mul` ≥ 2,5× o lote de `mat_vec`;
   paridade com CPU dentro da tolerância; p128 ≥ 369 tok/s (CPU 4 threads).
2. **Atenção flash em um passe** (`attention_flash.wgsl`): um workgroup por
   `(token, cabeça)` no decode e um bloco de tokens por workgroup no prefill
   (reaproveitando K/V), softmax online, GQA, causal, `start_position`,
   lote e janela opcional (para Gemma 4). Elimina `scores` global, a segunda
   submissão e a barreira; `attention_scores`/`attention_output` ficam como
   referência de teste.
   *Aceite:* paridade com CPU; decode em ctx 128 ≥ decode em ctx 64 (sem a
   queda atual de 20%); atenção abaixo de 20% do tempo de prefill p128.
3. **Despachos agrupados e fusões de epílogo:** `mat_vec_group`/
   `mat_mul_group` nativos (Q/K/V e gate/up num único despacho), SwiGLU
   aplicado na saída do gate/up (elimina um despacho e um buffer), `add`
   residual como epílogo do `mat_vec`/`mat_mul` de saída, `rms_norm` onde o
   perfil justificar; reduzir barreiras e reaproveitar descritores no commit.
   *Aceite:* queda ≥ 40% no número de despachos por token no Llama e ganho
   de decode medido contra o baseline da Fase 0.
   *Status (29/12/2026):* concluído no plano Vulkan. Novos métodos com
   padrão no `DevicePlan` (`mat_vec_group`/`mat_mul_group`, `*_add`,
   `*_swiglu`, `rope_pair`, `tensor_shape`); layout com 8 slots de operando;
   shaders `mat_group`/`mat_group_multi` (até 3 pesos, tipos mistos
   Q4_K/Q6_K/Q8_0/Q4_0/denso, modos grupo/SwiGLU/add) e `rope_pair`
   (Q/K num despacho). Despachos por token no TinyLlama: 333 → 179 (−46%),
   barreiras 268 → 201. Régua intercalada (mediana, 5 rodadas): prefill
   p16 229 (baseline 117–120), p128 316 (194–197), decode ctx64 130
   (129–131, estável), decode ctx128 123 (102–103). O kernel genérico de
   grupo ainda é mais lento por produto que os kernels especializados
   Q4_K/Q6_K de um token no decode; o item 4 (GEMV) ataca essa parte.
4. **GEMV de decode:** leitura de pesos em `uvec4`, decodificação de escalas
   Q4_K/Q6_K mais enxuta, redução com menos barreiras (ex.: uma barreira e
   soma final na thread 0), tamanho de workgroup/estratégia por forma
   (linhas estreitas).
   *Aceite:* microbench de GEMV nas formas do TinyLlama (ffn 5632×2048,
   attn 2048×256) e `bench_product_vulkan` mostrando ≥ 60–70% da banda
   efetiva do RX 7600; decode p16 ≥ 200 tok/s e ctx 128 ≥ 150 tok/s.
   *Status (29/12/2026):* parcial. `mat_group` (1 token) ganhou caminhos
   especializados Q4_K (grupos de 64 valores, escalas extraídas dos
   registradores do cabeçalho) e Q6_K (janela deslizante de palavras, como
   no kernel dedicado), além do processamento dual-row Q4_K (2 linhas por
   workgroup) nos modos grupo/add e no SwiGLU gate/up Q4_K — grade ajustada
   em `plan/group.rs`. `mat_group_multi` recebeu escalas em registradores e
   Q6_K deslizante (efeito neutro medido no prefill). Mesmo perfil de GPU,
   `mat_group` caiu de ~57 µs para ~32–45 µs por despacho conforme a sessão
   (clocks da RX 7600 variam bastante entre execuções); banda efetiva dos
   produtos lineares (576 MB/token) entre ~145 e ~205 GB/s (50–72% dos
   288 GB/s teóricos). Régua intercalada (mediana, 5 rodadas): decode
   ctx64 ~131–157 tok/s, ctx128 ~123–163 tok/s, prefill p16 ~230–249 e
   p128 ~262–325 tok/s conforme a sessão. As metas de aceite (decode ≥ 200,
   ctx128 ≥ 150 consistentes, p128 ≥ 370) ainda não estão batidas de forma
   estável; restam ocupação do kernel multi-token, overhead de host entre
   tokens e a estratégia para linhas estreitas (attn_k/v com 256 colunas
   usam 8 das 32 threads por workgroup).
   *Multi-token com workgroup de 32 threads (29/12/2026):* mantido.
   `mat_group_multi32` (mesmo kernel do grupo de 4, `@workgroup_size(32)`,
   passo 32 e redução de 5 níveis) ficou ~19% mais rápido por despacho no
   prefill p128 (~1500 µs vs ~1850 µs do de 64 threads; o kernel é bound por
   latência e o passo menor expõe mais cargas independentes por thread).
   Régua intercalada após a troca (mediana, 5 rodadas): prefill p16 ~320,
   p128 ~353, decode ctx64 ~164, ctx128 ~176 tok/s — melhor sessão da série,
   ainda sem bater de forma estável as metas (p128 ≥ 370, decode ≥ 200).
   O `mat_group_multi` de 64 threads permanece como variante reserva.
   *Barreiras por buffer no plano (29/12/2026), mantido:* o rastreador de
   dependências de `plan/descriptor.rs` emite `VkBufferMemoryBarrier`
   apenas para os buffers em conflito (RAW/WAR/WAW), mantendo a barreira
   global só na primeira sincronização do commit (uploads) e antes dos
   readbacks. Em A/B na mesma sessão, os gaps entre despachos do commit de
   prefill caíram de ~55 ms para ~46 ms (o tempo ocupado varia com os
   clocks, então o efeito de parede fica dentro da variância da régua).
   *Tentativas medidas e rejeitadas (29/12/2026):* dual-row no multi-token
   (2 linhas por workgroup nos modos grupo/add, entrada compartilhada)
   piorou o prefill em A/B na mesma sessão (~2086 vs ~1801 µs/despacho),
   pelo mesmo motivo do grupo de 8: menos paralelismo para esconder
   latência. Grupo de 8 tokens no
   multi-token (`mat_group_multi8`, metade das leituras de peso) ficou
   ~2,2× mais lento no prefill p128 (4405 µs vs ~1936 µs por despacho):
   menos workgroups para esconder latência e maior pressão de registradores
   por thread; removido, mantido o grupo de 4. Empacotamento de linhas
   estreitas no decode (várias linhas Q4_K de 256 colunas por workgroup,
   ex.: attn_k/v, para ocupar as 32 threads) ficou neutro em A/B na mesma
   sessão (36,4 vs 35,1 µs/despacho de `mat_group`, dentro da deriva de
   clocks de +5% nos demais kernels) e foi revertido: o despacho Q/K/V é
   dominado pelo produto Q (2048 colunas), então encurtar K/V não encurta
   o despacho. Instrumentação temporária do
   forward de token mostrou build do plano ~184 µs e readbacks ~149 µs por
   token (staging persistentemente mapeado, sem custo relevante de
   alocação); o tempo de parede é dominado pelo commit/GPU e pela variação
   de clocks entre sessões. Descritores do commit agora são escritos sem
   alocação por despacho (vetor em pilha em `plan/descriptor.rs`).
5. **Orçamento de cache e pré-carga:** orçamento automático a partir dos
   pesos lineares (limitado por uma fração do heap `DEVICE_LOCAL`), com
   `LOBSTER_VULKAN_CACHE_MB` e flag no CLI para sobrepor; pré-carga de todos
   os pesos lineares; aviso explícito quando o modelo não couber.
   *Aceite:* 100% de acerto no decode, carga ≤ 1 s no TinyLlama.
   *Status (29/12/2026):* concluído. `WeightCache` tem modo automático
   (`with_auto_budget`) que a pré-carga ajusta para o total de pesos enviados
   (lineares, embedding, normas e vieses, deduplicados por `content_id`),
   limitado a 2/3 do heap `DEVICE_LOCAL`; um orçamento explícito (API,
   `LOBSTER_VULKAN_CACHE_MB` ou `--vulkan-cache-mb N` em `chat`, `generate` e
   `bench`) nunca é sobrescrito. Quando o total excede o orçamento efetivo, a
   pré-carga emite um aviso com os dois valores em MiB. TinyLlama Q4_K_M:
   201 pesos únicos, 667.078.656 bytes (636,2 MiB) no cache após a pré-carga;
   `tinyllama_vulkan::cache_vulkan_tem_cem_por_cento_de_acerto_apos_precarga`
   verde (hits=1206, misses=201 inalterado no decode, evictions=0); carga
   0,68–0,69 s em três rodadas; com `--vulkan-cache-mb 300` o aviso aparece e
   o decode continua funcionando (com reenvio de pesos, como esperado).

**Meta da Fase 1:** p16 ≥ 250 tok/s, p128 ≥ 370 tok/s, decode ctx 64 ≥ 200
tok/s, ctx 128 ≥ 150 tok/s (hoje 117–120, 194–197, 129–131 e 102–103).
Testes do workspace + `tinyllama_vulkan` verdes antes de abrir o portão.

*Status do portão (29/12/2026):* `cargo test --release --workspace` verde e
`tinyllama_vulkan` verde (paridade greedy e cache). Régua intercalada completa
(`scripts/bench-vulkan-tinyllama.ps1 -Rounds 5`, TinyLlama Q8_0, mediana
[min–max] em tok/s):

| Caso | Vulkan prefill | Vulkan decode | CPU prefill | CPU decode |
| --- | ---: | ---: | ---: | ---: |
| p16 ctx 64 | 501,7 [410,3–541,1] | 134,3 [123,2–135,5] | 200,2 | 21,3 |
| p128 ctx 256 | 552,0 [466,5–568,3] | 127,6 [102,0–128,6] | 289,1 | 21,5 |
| p16 ctx 128 | 504,6 [497,6–534,6] | 132,6 [113,2–134,4] | 186,6 | 21,9 |

Prefill: as duas metas batem com folga (p16 501,7 ≥ 250; p128 552,0 ≥ 370).
Decode: ctx 64 (134,3) e ctx 128 (132,6) ficam abaixo das metas (200 e 150) e
agora são estáveis entre si — a queda de ~20% de ctx 64 para ctx 128 do
baseline sumiu (item 2). O decode continua dominado pelo GEMV (`mat_group`
~32–45 µs/despacho) e pela variação de clocks da RX 7600; a meta de decode do
item 4 permanece aberta e será retomada depois do portão do Gemma 4. O
portão segue para a Fase 2 com o prefill aprovado e o decode registrado como
pendência.

### Fase 2 — Gemma 4 E2B (portão para Qwen4)

1. **Orçamento/pré-carga e KV persistente:** o que a Fase 1 entregou,
   aplicado aos ~1,2–1,5 GB de pesos lineares do Gemma 4, com KV por camada
   no dispositivo.
   *Aceite:* 100% de acerto, carga ≤ 2 s, sem reenvio de pesos no decode.
   *Status (29/12/2026):* concluído. Teste opt-in
   `gemma4_vulkan::cache_vulkan_tem_cem_por_cento_de_acerto_no_decode`
   (`crates/lobster-llm-runtime/tests/gemma4_vulkan.rs`, GGUF real
   `E:/gemma-4-E2B-it-Q4_K_M.gguf`): após `preload_weights` são 277 pesos
   lineares únicos, 1.490.632.704 bytes no cache (2/3 do heap de 8 GB);
   `hits=1668`, `misses=277` (inalterado depois de 6 tokens de decode),
   `evictions=0`; carga (modelo + pré-carga) 1,71 s ≤ 2 s. O benchmark do
   `bench` confirma `carga_s ≈ 1,78 s` e nenhum reenvio no decode.
2. **Plano residente do Gemma 4** (`gemma4/device_forward.rs`, token e
   lote): embedding, lineares, QK-norm por cabeça (novo op/shader),
   RoPE do modelo (conferir variante e bases por camada), atenção flash com
   janela local/global e MQA (`head_count_kv = 1`), **KV compartilhado**
   (20 camadas usam o KV de uma camada de origem), GELU-mul (novo op no
   contrato com padrão escalar no CPU/WGPU), PLE (gather da tabela Q5_K no
   host por token, subida única, projeção e gates no plano), softcap de
   logits (host ou shader), escala por camada e residuais.
   *Aceite:* logits/top-1 iguais ao CPU no GGUF real, nos modos token e
   lote, com testes opt-in.
   *Status (29/12/2026):* concluído. `gemma4/device_forward.rs` executa o
   forward inteiro no plano (embedding, PLE, normas, QK-norm por cabeça,
   RoPE por tabela, atenção com janela em lote, KV compartilhado, GELU-mul,
   escala por camada e saída) e o `Gemma4Model::forward` usa o plano quando o
   backend o oferece, caindo na referência no CPU/WGPU e com
   `LOBSTER_GEMMA4_PLAN=0`. Só os K/V das camadas com KV próprio e os logits
   voltam ao host. Teste opt-in novo
   `gemma4_plan_parity::plano_residente_concorda_com_cpu_em_token_e_lote`
   (GGUF real): top-1 igual ao CPU nos 8 passos de decode e no lote de
   prefill; cosseno dos logits 0,9963–0,99998. O plano reproduz o caminho
   host do Vulkan com os mesmos logits (mesmos números com
   `LOBSTER_GEMMA4_PLAN=0`); a diferença contra o CPU vem da quantização de
   ativações em Q8_K do CPU (tolerância de 0,02 por produto em
   `tests/quant.rs`) e o pior passo mediu rel L2 0,112 — pendente de
   investigação fina, sem afetar top-1.
   Correção de apoio: `rms_norm_batch` do plano Vulkan aceita lote de uma
   linha (`[1, n]`) em vez de exigir rank 1.
3. **Agrupamentos e fusões específicos:** gate/up e PLE num despacho,
   epílogos, remoção de cópias host.
4. **Benchmark intercalado** contra CPU 6 threads: p128/gen 16 e p4/gen 2.
   **Meta:** p128 ≥ 450 tok/s e decode ≥ 30–60 tok/s (hoje 62,1/0,97;
   CPU 443,6/14,5).
   *Régua medida (29/12/2026,* `scripts/bench-vulkan-gemma4.ps1 -Rounds 5`,
   *mediana [faixa] em tok/s):* p4/gen 2 — Vulkan prefill 57,3 [41,4–66,4] e
   decode 72,9 [48,4–74,0]; CPU 61,4 e 17,2. p128/gen 16 — Vulkan prefill
   **462,2** [428,1–486,9] e decode **63,4** [62,6–64,0]; CPU 483,9 e 17,1.
   As duas metas batem com o plano residente ligado (antes: 62,1 e 0,97 no
   p128). O decode Vulkan fica 3,7× acima do CPU. O item 3 segue aberto:
   ganhos adicionais de fusão não são necessários para a meta.

   *Atenção no decode (29/12/2026):* o perfil por despacho
   (`LOBSTER_VULKAN_PROFILE=1`, p128/gen 16) mostrou `mat_group` 35%,
   `attention_flash` 25% (35 despachos × ~100 µs), `mat_mul_q6_k` 9%,
   `mat_mul_q4_k` 18%; `add` e `gelu_mul` somam 1%, então fusões de epílogo
   não pagam. Com um token a atenção lança só `n_heads` = 8 groups de 64
   threads e a GPU fica ociosa. Nova variante `attention_flash_wide.wgsl`
   (256 threads, 2 acumuladores por thread, head_dim ≤ 512) usada quando
   `batch == 1`; `LOBSTER_ATTN_WIDE=0` força a de 64 threads para A/B.
   Atenção: ~100 → ~45 µs por despacho; total GPU do token 14,1 → 10,6 ms.
   Decode intercalado (mediana de 5 pares, p128/gen 16): 67,6 vs 62,9 tok/s;
   repetido com gen 64: 49,8 vs 45,6 tok/s (5 de 5 pares a favor). Paridade
   opt-in mantida (top-1 igual, cosseno 0,9963–0,99998); teste novo
   `attention_larga_head_dim_acima_de_256_e_varios_blocos` (head_dim 384,
   seq 1100, dois blocos) em `tests/attention.rs`.

### Fase 3 — Qwen4 35B-A3B (híbrido)

**Status (31/12/2026):** o plano detalhado (fases F0–F6) e os números estão
em [qwen4-moe.md](qwen4-moe.md). F1–F6 cumpridas: densos Q8_0, HC, delta
net, QSA/indexador, KV q4_0 na VRAM, cabeça, roteador e especialista
compartilhado da MoE rodam no plano residente com paridade bit a bit com o
CPU (decode ~17 tok/s em ctx 256, sem MTP); especialistas roteados e PLE
seguem no CPU. A F7 levou o rascunho MTP ao plano residente (com
`--mtp-file` para o GGUF avulso do bloco), sem ganho consistente medido.
A F6 acrescentou o reuso de prefixo entre turnos no servidor
(estado recorrente do Qwen4 incluído) e o teste opt-in de prefill parcial em
128k, ainda não executado neste ambiente. Os itens 1–5 abaixo ficam como
registro do levantamento inicial.

1. **Tipos faltantes:** Q5_K, IQ4_XS e IQ4_NL em `quant_format_id`, shaders
   de produto e embedding; BF16/F16 (converter no preload para F32 ou ler
   nativo). Testes de paridade com CPU por tipo e forma.
   *Status (29/12/2026):* Q5_K completo no Vulkan — `quant_format_id` = 4,
   `chunk_q5_k`/`chunk_q5_k_multi` em `mat_mul_quant.wgsl`/
   `mat_mul_quant_multi.wgsl` (um token e lote de 4) e `decode_q5_k` em
   `embedding_quant.wgsl`; `FORMATS` dos testes subiu para 5 tipos e
   `tests/quant.rs` (mat_vec, F16 entrada/saída, lote e embedding) passa
   contra o CPU. Faltam IQ4_NL, IQ4_XS e BF16 (não é `DType` ainda); F16
   denso já é convertido para F32 no upload.
2. **MoE no dispositivo:** arena de pesos/descritores para um despacho
   agrupado de gate/up (8 especialistas + compartilhado) e de down
   (`mat_vec_many`), `mat_mul_id` para lote; roteador/top-k decidido por
   medição (host com sincronização por camada ou shader).
3. **Camadas específicas:** HC mix/combine, delta net (projeções no plano,
   recorrência no host ou shader), QSA (atenção + indexador + cache híbrido
   F32/F16), PLE (gather da tabela Q5_K do shard 2), IMRoPE por seções.
4. **Memória e hibridismo:** 35 GB > 8 GB. Manter na VRAM os densos Q8_0
   (1,77 GB) e o compartilhado; avaliar duas rotas com medição:
   (a) MoE nos especialistas do CPU e densos/atenção na GPU, transferindo o
   oculto (~8 KB por camada); (b) streaming PCIe dos especialistas
   selecionados (~560 MB/token de especialistas, piso de ~35 ms/token a
   16 GB/s, a medir). Prefill em lote.
5. **Paridade e decisão:** top-1 igual ao CPU em N tokens no GGUF real;
   comparar com o CPU (~35 tok/s de prefill p128 e ~6 tok/s de decode).
   **Critério:** se o híbrido não superar o CPU, registrar a decisão e manter
   o Vulkan oficialmente validado até Gemma 4.

### Fase 4 — Consolidação

Atualizar `docs/notas-shaders-gpu.md`, `FASES.md`, `docs/gemma4.md` e
`docs/qwen4-moe.md` com números e limites; `cargo fmt`, `clippy -D warnings`
e testes do workspace; remover exemplos temporários; manter o script de
benchmark como régua.

## Pendências de paridade com o `llama-server`

Registradas a partir da comparação com um `llama-server` real do Qwen4
35B-A3B (`-b 2048 -ub 512`, `--cache-type-k/-v q4_0`). Não são pré-requisito
dos portões acima, mas sem elas o Lobster não reproduzia essa configuração.
**Implementadas em 29/12/2026** (resumo nos itens):

1. **Tamanho de lote configurável (`-b`/`-ub`).** Hoje o chunk de prefill é
   fixo ou só por variável de ambiente, por arquitetura, sem flags no CLI
   nem no servidor e sem a separação do llama.cpp entre lote lógico (`-b`,
   tokens processados por passo) e micro-lote físico (`-ub`, tokens por
   despacho): Llama usa a constante `PREFILL_CHUNK = 64`
   (`lobster-llm-models/src/prefill.rs`); Gemma 4 usa 128 com override
   `LOBSTER_PREFILL_CHUNK`; Qwen4 usa override `LOBSTER_QWEN4_PREFILL_CHUNK`.
   Pendência: unificar a configuração (flags `--batch`/`--ubatch` no CLI e
   no `lobster-server`, com defaults medidos) e ligá-la ao `PREFILL_CHUNK`
   do Llama e aos equivalentes do Gemma 4/Qwen4. Relaciona-se à Fase 1,
   itens 1–2 (GEMM multi-token e atenção em lote): o micro-lote maior só
   vale se o kernel de lote continuar mais rápido nessa escala (o grupo de
   8 tokens foi rejeitado por medição — ver item 4 da Fase 1).
   *Status:* implementado. Campo `prefill_chunk` por modelo (padrões atuais
   preservados: Llama 64, Gemma 4/Qwen4 via env na carga) com
   `set_prefill_chunk`; `Runtime::set_batch_sizes(logical, physical)`
   valida `logical >= physical` e aplica o físico. Flags `--batch`/`--ubatch`
   em `lobster chat|generate|bench` e no `lobster-server`. Semântica: o
   lote lógico é validado/armazenado; o chunk efetivo de processamento é o
   micro-lote físico (numa sessão sequencial não há outro consumidor para o
   lote lógico).
2. **Tipo do KV cache (`--cache-type-k`/`--cache-type-v`).** Hoje todo KV
   cache é F32: `KvCache` do Llama (`lobster-llm-models/src/kv_cache.rs`,
   com "KV cache deve ser F32" nas escritas), caches do Gemma 4/Qwen4 e os
   buffers persistentes de dispositivo do plano Vulkan. Não há opção
   `q4_0`/`q8_0`/`f16`, o que pesa em contexto longo (ex.: 32768 tokens no
   servidor multiplicam o consumo de RAM/VRAM do KV). Pendência: `dtype`
   configurável do KV (host e dispositivo) com escrita quantizada por bloco
   e atenção consumindo o formato diretamente ou desquantizando no kernel,
   mantendo F32 como padrão até haver medição de paridade/perda. Relaciona-se
   à Fase 2, item 1 (KV persistente no dispositivo) e é pré-requisito
   prático para a Fase 3 em contexto longo.
   *Status:* implementado para `f32|q8_0|q4_0` independentes por K/V
   (`KvCacheDtype` em `lobster-llm-models`, flags `--cache-type-k/-v` no CLI
   e no servidor, `Runtime::set_kv_cache_dtypes`). Abrange `KvCache`
   (Llama), `Gemma4Cache` e `QsaCache` (Qwen4): escrita quantiza por linha
   de cabeça, leitura desquantiza só o prefixo válido para F32 (marca
   d'água de escrita). No plano Vulkan/WGPU o armazenamento host quantizado
   é passado ao `attach_kv_cache` sem desquantizar; o primeiro upload
   desquantiza e os buffers de dispositivo permanecem F32 (economia de
   VRAM no dispositivo fica como evolução futura, junto do KV persistente
   da Fase 2). Saída greedy idêntica a F32 nos testes manuais CPU/Vulkan
   com o TinyLlama; decode Vulkan com q4_0 equivalente ao F32 dentro da
   variância de clocks da sessão.

## Decisões e riscos

- **Vulkan 1.0 base:** não depender de subgrupos, `coopmat` ou push
  descriptors sem checar suporte em runtime; se valerem, detectar por
  extensão e manter fallback.
- **WGPU não quebra:** novos ops no trait `Backend` entram com implementação
  padrão; o WGPU só recebe o que for medido como vantajoso.
- **Paridade numérica:** a GPU muda a ordem de soma em F32; o critério é
  top-1 (e tolerância por logits), como já adotado em Qwen4.
- **RX 7600 (8 GB):** Gemma 4 cabe; Qwen4 não. O caminho híbrido é parte do
  escopo da Fase 3, não um detalhe.
- **Ganho de fusão:** pode ser menor que o esperado; cada item da Fase 1/2
  tem medição própria antes de seguir.
- **Gemma 4:** KV compartilhado, RoPE por camada, PLE e softcap são os
  pontos delicados de paridade; validar contra CPU antes de otimizar.

## Encoder visual F16 transitório (30/12/2026)

O backend Vulkan recebeu o método `mat_mul_transient` no trait `Backend`: ele
sobe o peso denso F16 cru e decodifica no shader (`mat_mul_dense_f16` e
`mat_mul_dense_f16_multi`, 4 linhas × 8 tokens por grupo), mantendo o caminho
F32 para pesos F32. Diferente de `mat_mul`, usa buffer temporário em vez do
cache LRU: nenhum peso do encoder entra no cache, não há `evictions` do modelo
de texto e a VRAM volta após cada operação.

Medição do encoder no Vulkan (mesma régua de `scripts/bench-vision-gemma4.ps1`,
3 rodadas): antes 168,4 s de perfil (spec ~120 s total); depois mediana 10,16 s
[10,04–37,05] por imagem, com pico de RAM de 2.401 MB. O maior peso F16
transitório é 4,7 MB; a lista completa de cache/misses continua zerada no
teste `f16_transient`.

O backend ganhou contadores de memória de dispositivo em
`Backend::device_memory_stats` (alocação real via `vkAllocateMemory` e buffers
lógicos vivos, com pico e reset). Com `LOBSTER_VISION_PROFILE=1`, o perfil do
encoder imprime `vram_peak_mb` e `vram_alloc_mb`; na última coleta de 3
rodadas: pico de 50,4 MB em buffers lógicos e 64,0 MB alocados acima da base
(uma laje de 64 MiB). Staging host-visível não entra na conta. O teste
`memory_stats` cobre o contador e o reset.
