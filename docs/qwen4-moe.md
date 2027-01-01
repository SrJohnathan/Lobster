# Plano Qwen4 35B-A3B (`qwen4exp`)

Base: commit `4a7c86c` (30/12/2026), lido no código e nos docs. Nada foi compilado nem medido nesta revisão: os números vêm da versão anterior deste documento e de `vulkan-aprimoramento.md`.

## 1. Objetivo

- Decode de **17 tok/s sem MTP** no i5-13400F, 64 GB, RX 7600 8 GB.
- Contexto de 128k.
- Paridade com o CPU e o llama.cpp pela regra da seção 6.

## 2. O que já existe

| Área | Estado |
|---|---|
| GGUF multi-shard | Pronto |
| Tipos Q5_K, IQ4_XS, IQ4_NL no CPU | Pronto |
| Tronco (HC, delta net, QSA, PLE, MoE) no CPU | Pronto |
| AVX2, lotes de 4 tokens, `mat_mul_id`, spin no pool | Pronto |
| Prefill em lote (chunk 128) | Pronto |
| Template Qwen4, Jinja, raciocínio e tools | Pronto |
| MTP | Pronto no CPU e no plano Vulkan (F7), opcional, sem ganho consistente medido |
| Arquivo MTP separado (`--mtp-file`) | Pronto no runtime, CLI e servidor (F7) |
| KV `f32`/`q8_0`/`q4_0`, chaves do indexador em F16 | Pronto no host |
| `--batch`/`--ubatch`, CLI e servidor | Pronto |
| Cache de repack dos especialistas | Opcional, sem ganho medido |
| Reuso de prefixo entre turnos no servidor | Pronto (F6): sessão encurtada ao fim do prompt anterior |
| Vulkan: Q5_K, `mat_vec_group`, `mat_mul_group`, plano residente (Gemma 4) | Base reaproveitável |

Referência de CPU (4 threads em P-cores):

| Medida | Lobster | llama.cpp |
|---|---|---|
| Decode | 5,8–6,3 tok/s | 6,2–6,8 tok/s |
| Prefill, prompt 128 | 31,6–33,3 tok/s | 32,9–34,0 tok/s |

## 3. O que não existe

- Forward completo do Qwen4 no Vulkan: densos Q8_0, HC, delta net, QSA, KV
  q4_0 e cabeça já rodam no plano residente (F1–F3); a MoE e o PLE seguem no
  CPU.
- Vulkan: IQ4_XS, IQ4_NL, `mat_vec_many`, `mat_mul_id`.
- Vulkan: PLE (gather da tabela) e kernels multi-token de Q5_K/IQ4_XS no
  prefill do plano.
- KV F32/F16/q8_0 na VRAM fora do plano Qwen4 (Llama/Gemma seguem com buffers
  F32 no dispositivo; o Qwen4 híbrido usa q4_0).
- Validação de 1M com prefill real (só a alocação foi testada).
- Visão para Qwen4 (fora deste plano).

## 4. Por que o híbrido

Cada token de decode lê cerca de 2,5 GB de pesos: 1,77 GB densos (Q8_0) e 0,76 GB de especialistas (0,63 GB dos 8 escolhidos + 0,13 GB do compartilhado, medidos na F0). Com RAM a 2667 MHz em dois canais (teto teórico perto de 42 GB/s; medido 27,7 GB/s com 4 threads na F0), o CPU sozinho fica limitado a cerca de 11–17 tok/s **no melhor caso teórico**. Para chegar a 17 tok/s na prática, os densos precisam ir para a GPU.

Divisão proposta:

- **GPU:** densos, atenção, delta net e cabeça de saída.
- **CPU:** especialistas e PLE (leitura por linha).

VRAM em 128k (RX 7600: 8 176 MiB, 7 362 MiB livres; descontados 1 688 MiB
dos densos e 256 MiB de rascunho), só para o KV das 10 camadas do tronco
(46,25 KiB/token em F32):

| KV | Tamanho em 128k | Com os 1,77 GB densos | Livre para especialistas | Camadas de especialistas |
|---|---|---|---|---|
| F32 | 5,78 GiB (6,21 GB) | 7,55 GiB | não cabe com folga | — |
| F16 | 2,89 GiB (3,10 GB) | 4,66 GiB | ~2,4 GiB | ~4 de 40 (11%) |
| q8_0 | 1,54 GiB (1,65 GB) | 3,31 GiB | ~3,8 GiB | ~6 de 40 (17%) |
| q4_0 | 0,81 GiB (0,87 GB) | 2,58 GiB | ~4,5 GiB | ~8 de 40 (23%) |

O KV vai em **q4_0** (4 bits): é o que libera ~4,5 GiB para ~8 camadas de
especialistas na VRAM — as maiores, 32–39 (Q5_K/Q6_K, tipos que o Vulkan já
tem), 4,74 GB. F16 ou q8_0 só se a paridade do q4_0 falhar.

## 5. Fases

Cada fase só avança quando o critério de aceite passar.

### F0: Régua (curta)
- Script intercalado Lobster/llama.cpp para CPU e híbrido, com mediana de 5 rodadas.
- Medir a banda real de RAM e o custo de uma ida e volta CPU↔GPU.
- Medir o llama.cpp híbrido com o mesmo contexto e sem MTP.
- **Aceite:** tabela de baseline e tempo estimado por token na divisão proposta. Se a estimativa passar de 59 ms (17 tok/s), rever a divisão ou a meta antes da F1.

**Resultado (30/12/2026, base `20a6082`):**

Script `scripts/bench-qwen4-f0.ps1`: motores intercalados, 4 threads fixados
nos P-cores (máscara `0x55`), 5 rodadas, mediana [faixa], aquecendo mmap e
pipelines antes das rodadas. `llama_cpu` = `target/llama-nmake` (build só
CPU, `-ngl 0`); `llama_hibrido` = `target/llama-vulkan` (`-ngl 99 -cmoe`:
densos e atenção na GPU, especialistas no CPU), mesmo contexto, sem MTP.
Saída bruta em `target/qwen4-f0.json`.

| Caso | Motor | Prefill tok/s (ms/tok) | Decode tok/s (ms/tok) |
|---|---|---|---|
| p16/g16, ctx 128 | Lobster CPU | 19,2 [18,2–20,5] (52,0) | 6,2 [5,9–6,4] (160,5) |
| p16/g16, ctx 128 | llama.cpp CPU | 13,4 [12,5–16,2] (74,4) | 6,3 [5,9–6,5] (159,7) |
| p16/g16, ctx 128 | llama.cpp híbrido | 12,8 [11,7–12,9] (78,4) | 9,5 [8,9–9,7] (105,7) |
| p128/g16, ctx 256 | Lobster CPU | 34,3 [29,1–36,6] (29,2) | 4,6 [4,5–7,0] (216,9) |
| p128/g16, ctx 256 | llama.cpp CPU | 30,3 [25,3–35,7] (33,0) | 5,6 [4,3–7,2] (177,9) |
| p128/g16, ctx 256 | llama.cpp híbrido | 17,6 [14,4–18,4] (56,7) | 11,0 [7,6–12,5] (91,2) |

- O prompt do llama.cpp é texto: 12 e 161 tokens efetivos (Lobster: 16 e
  128); a coluna ms/tok é a comparação justa. O decode do llama.cpp tem 15
  passos (16 tokens pedidos) contra 16 do Lobster.
- As rodadas 3–5 de p128 caíram num pico de carga externa (Lobster 4,5–4,6
  contra 6,6–7,0 nas duas primeiras; híbrido 7,6–7,8 contra 11,0–11,5); a
  faixa registra isso. Na janela estável (p16): Lobster 6,2, llama.cpp CPU
  6,3, híbrido 9,5 tok/s.
- O híbrido do llama.cpp ganha 1,5–1,7× no decode e **perde** no prefill
  (17,6 contra 30,3–34,3 tok/s): os kernels Vulkan do Qwen4 no llama.cpp
  ainda não pagam no lote.

Componentes medidos:

- **Banda de RAM** (`memory_bandwidth`, 1024 MiB, 4 passagens, 5 rodadas):
  1 thread 17,6 [16,4–19,8] GB/s; 4 threads **27,7 [25,1–28,9] GB/s**;
  6 threads 28,8 [27,4–29,9]; 10 threads 29,6; 16 threads 30,7 GB/s. O teto
  real com 4 threads é ~28 GB/s, não os ~42 GB/s teóricos.
- **VRAM** (`bench_product_vulkan`, 65536×2048, 1 token): mat_vec f32
  536,9 MB em 3,640 ms = **148 GB/s**; mat_vec Q8_0 142,6 MB em 1,347 ms =
  **106 GB/s**; mat_mul f32 (lote 4) 239 GB/s; mat_mul Q8_0 101 GB/s.
- **Ida e volta CPU↔GPU** (`bench_product_vulkan`, 64×256 e 1024×1024): op
  síncrona completa (upload + dispatch + espera + download) **0,074–0,140
  ms**; payload pequeno custa ~1 µs de upload/download; o resto é dispatch +
  fence (0,07–0,14 ms).
- **Perfil do decode no Lobster** (4 threads, `LOBSTER_QWEN4_PROFILE=1`,
  p128): total 207–242 ms/token; `mix` 19–26, `attn` 75–80 (qkv 9,5, index
  1,4–3,4, núcleo 1,8–2,2, projeções densas Q8_0 ~63), `moe` 48–59 (roteador
  4,0–6,5, gate/up 25–31, down 15–18, compartilhado 3,8–4,1), `ple` 1,9–2,3,
  `head` 0,2; logits (cabeça Q8_0) ficam fora do perfil.
- **Bytes do MoE por token** (contados nos tensores do shard 1, camadas 0–39):
  8 de 256 especialistas = **0,630 GB**; especialista compartilhado = 0,134 GB;
  total **0,763 GB**. O compartilhado lê a ~33 GB/s (4,0 ms para 0,134 GB),
  mas os 8 escolhidos leem a ~15,7 GB/s (40 ms para 0,630 GB).

Estimativa por token na divisão proposta (densos na GPU; especialistas e PLE
no CPU; orçamento de VRAM com KV q4_0 em 128k, ver seção 4):

| Parcela | Bytes/token | Base medida | ms/token |
|---|---:|---|---:|
| Especialistas no CPU (32 camadas) | 0,589 GB | perfil `moe` a ~16 GB/s | 34–37 |
| Idem, no teto de RAM medido | 0,589 GB | 27,7 GB/s | 21,3 |
| Idem, na taxa do compartilhado | 0,589 GB | 33 GB/s | 17,9 |
| Densos (projeções + cabeça) na GPU | 1,77 GB | mat_vec Q8_0 106 GB/s | 16,7 |
| Idem, a 148 GB/s | 1,77 GB | mat_vec f32 | 12,0 |
| Especialistas na GPU (8 camadas, 32–39) | 0,174 GB | 106 GB/s | 1,6 |
| PLE no CPU | — | perfil | ~2 |
| Sincronizações (40 camadas) | — | 0,07–0,14 ms cada | 3–6 |
| **Total hoje** | | | **57–63 → 16–17 tok/s** |
| **Total com MoE no teto de RAM** | | | **45–47 → 21–22 tok/s** |
| **Total com MoE a 33 GB/s e GPU a 148 GB/s** | | | **37–38 → 26–27 tok/s** |

**Decisão (portão da F0):** com o KV em **q4_0** em 128k (~4,5 GiB livres
para 8 camadas de especialistas na GPU, seção 4), a estimativa fica **em
cima** do orçamento de 59 ms com os componentes de hoje (57–63 ms, 16–17
tok/s) e passa com folga quando o MoE do CPU chega ao teto de RAM medido
(45–47 ms, 21–22 tok/s). O híbrido do llama.cpp medido (91–106 ms, 9,5–11
tok/s) fica acima porque hoje ele roda **todos** os especialistas no CPU, a
~16 GB/s, sem o KV q4_0 nem as 8 camadas na VRAM. Portão aprovado com uma
condição: o MoE do CPU precisa ir de 44–48 ms (~16 GB/s) para ≤ 36 ms
(≥ 21 GB/s nos 0,589 GB que sobram). O espaço está nos kernels/threads, não
na memória: o compartilhado já lê a 33 GB/s e a RAM entrega 27,7 GB/s com 4
threads (28,8–30,7 com 6–16). Ações para F1/F4/F5: 6–8 threads no CPU do
híbrido (que só roda MoE); agrupar os `mat_vec` dos 8 especialistas
(`mat_vec_many`/`mat_mul_id` do CPU); subir as 8 camadas 32–39 (Q5_K/Q6_K)
para a VRAM na F5.

### F1: Protótipo híbrido mínimo
- Só os produtos densos grandes da delta net e a cabeça na GPU.
- **Aceite:** ganho medido sobre o CPU. Sem ganho, parar e investigar a sincronização.

**Resultado (30/12/2026):**

Implementação: `Qwen4Model::preload_hybrid` mantém na GPU os 61 pesos Q8_0
do caminho (`attn_qkv_gate`/`ssm_out` das 30 camadas delta net e
`output.weight` da cabeça, 1535 MiB, 0 expulsões), e o CPU fica com o tronco
(PLE, HC, MoE, QSA, `beta`/`alpha`, conv/norm/recorrência). Lote de prefill
continua todo no CPU; só o decode de um token usa a GPU, inclusive nos logits.
O runtime ativa o caminho quando `backend == Vulkan` e o modelo é Qwen4
(`Runtime::cpu_trunk`); o MTP fica desligado nesse modo.

Kernel `mat_mul_q8_0.wgsl` (um grupo de trabalho de 32 threads por linha, lendo
a linha de forma coalescida): a ativação é quantizada no host com
`q8_0::quantize_row` (a mesma referência do CPU) e enviada como 9 `vec4<f32>`
por bloco (escala + 32 quants inteiros em f32). No shader a soma inteira de
cada bloco é exata (ordem irrelevante) e só a cadeia sequencial de FMA por
linha fica na thread 0, na ordem das colunas — o mesmo `fma(bloco,
d_w * d_a, soma)` do kernel empacotado 8×8 do CPU. Foi a forma encontrada de
manter paridade bit a bit: os drivers Vulkan reescrevem divisão/recíproco e
contraem FMA em fast-math e erram por 1 ULP em empates `.5` (por isso
quantizar a ativação no host, não no shader). O caminho Q8_0 do CPU AVX2
também tinha um erro de empate no arredondamento (`scaled ± 0.5` somado em
f32); foi alinhado ao escalar em `q8_0_quant.rs`. Paridade bit a bit vale
contra o kernel empacotado do CPU (`rows % 8 == 0`, como todos os pesos Q8_0
do Qwen4); com linhas fora desse múltiplo o CPU cai no kernel bruto, que
difere em até 1 ULP.

Paridade medida (`target/qwen4-probe-f1f.txt` e `f1g.txt`,
`qwen4_hybrid_probe`, 16 passos): logits GPU × CPU com `max |dif| 0.000e0`;
oculto final idêntico bit a bit (`dif_oculto 0.00e0`) em 32/32 passos; top-1 e
top-4 iguais em 32/32 passos; prefill em lote idêntico (`0.000e0`). Pesos
reais `blk.0` (`qkv` e `ssm_out`): `|gpu-packed| 0.000e0`. Testes
`q8_paridade.rs`: 300 casos de empate, 20 casos multibloco e lote 16×96×3,
todos bit a bit iguais ao CPU (3/3); `delta_gpu.rs`: 2 testes verificam que o
caminho híbrido chama `mat_vec` no backend `gpu` só para `qkv`/`z` e `output`
(2 ou 3 chamadas por token, conforme combinado/separado) e bate bit a bit com
o CPU. `hibrido_real` (opt-in, `LOBSTER_QWEN4_SHARD1`) segue como diagnóstico.

Desempenho (`qwen4_hybrid_probe`, p16, 16 passos, 4 threads nos P-cores
`0x55`, passos alternados; decode sem a cabeça, que é medida à parte):

| Rodada | Híbrido ms/tok | CPU ms/tok | Diferença pareada ms |
|---|---|---|---|
| f1f | 120,6 [103,3–157,6] | 125,0 [111,6–164,9] | −8,8 [−42,5; +36,5] |
| f1g | 117,8 [104,7–160,9] | 132,9 [113,5–152,6] | −17,6 [−44,8; +47,5] |

Cabeça (logits 248320×2048): GPU 6,2 [6,0–8,7] ms contra 19,3–20,3 ms no
CPU, então o ganho ponta a ponta é maior que o da tabela. Pré-carga híbrida
1,55–1,63 s. A variação grande é da máquina (o mesmo CPU oscila 111–165 ms);
o pareado é a leitura mais estável, e foi negativo nas duas rodadas.

Sincronização investigada: são 60 idas e voltas por token (30 `qkv`/`z` + 30
`ssm_out`). Com `LOBSTER_VULKAN_PROFILE=1` a submissão custa 16–180 µs e a
espera 350–900 µs por operação. A espera ativa no fence é essencial: a espera
bloqueante (`vkWaitForFences`) ficou ~3× pior (0,75 contra 0,22 ms por
operação encadeada) e desligar o giro do pool do CPU também piorou. O custo
dominante não é o kernel (0,22 ms encadeado por operação Q8_0 12288×2048 e
4096×2048) e sim acordar a GPU ociosa: após 2 ms parada a mesma operação leva
0,55 ms (+0,33 ms), e entre duas operações da camada o CPU gasta ~1,4 ms no
tronco. A primeira versão do kernel (1 thread por linha, 32 linhas distantes
por warp) era 2,3× mais lenta (0,51/0,89 ms por operação) e deixava o híbrido
atrás do CPU (213,9 contra 152,3 ms/tok); trocar para 1 grupo de trabalho por
linha resolveu o acesso não coalescido. Os ~35 ms/token de despacho+sync
restantes são o alvo da F2 (plano residente, menos sincronizações).

**Decisão:** aceite cumprido (ganho medido, embora modesto: a F1 só tira do
CPU os densos da delta net e a cabeça). Seguir para a F2; o plano Vulkan ainda
usa o `MatMulQuant` antigo para Q8_0 e precisa passar a usar o kernel exato.

### F2: Delta net e HC residentes
- Projeções, `mix`/`combine` e recorrência no plano Vulkan.
- **Aceite:** top-1 igual ao CPU; menos sincronizações por token que na F1.

**Resultado (31/12/2026):**

Implementação: `qwen4/device_forward` (`hc_plan`, `delta_plan`, `step_plan`)
mantém no plano Vulkan o `mix`/`combine` das hyper-connections, as projeções
Q8_0 (`qkv`/`z`, `beta`/`alpha`, `ssm_out`), a conv causal, a L2 norm, os
portões, a recorrência delta net com estado persistente (`attach_delta_state`,
buffers por camada) e a norma com gate; a MoE continua no CPU e o combine
dela fica adiado em `pending` para o plano seguinte. A cabeça final também
roda no plano. O caminho Q8_0 do plano (`quantize_q8_0` + `mat_mul_q8_0`)
espelha o kernel empacotado do CPU; os pesos densos F16 do indexador
(`q_proj`/`k_proj`) passam por `MatMulDense` com diferença ~3e-7 relativa.
Sincronizações: 31 submissões por token (30 camadas delta net + cabeça),
contra 60 na F1. A paridade bit a bit do caminho foi fechada junto com a F3
(achados de reassociação do driver abaixo); o probe da F3 mede o mesmo
caminho com as camadas QSA também no plano.

### F3: QSA e KV no dispositivo
- Atenção completa, indexador, IMRoPE por seções.
- KV q4_0 (4 bits) na VRAM (0,81 GiB em 128k; ver seção 4).
- **Aceite:** paridade e contexto de 128k sem estourar os 8 GB.

**Resultado (31/12/2026):**

Implementação: as 10 camadas QSA rodam no plano Vulkan em duas submissões
cada (30 da delta net + 20 da QSA + 1 da cabeça = **51 sincronizações por
token**): projeções Q/K/V e do indexador, RMSNorm por cabeça, IMRoPE por
seções (`rope_table_partial` com tabela gerada no host), escrita do KV em
q4_0 (`kv_write_q4_0`), chaves cruas/agrupadas do indexador (`indexer_pool`),
pontuação dos blocos (`indexer_score`), seleção das células no host (mesma
regra do CPU), atenção sobre as células escolhidas lendo K/V q4_0 direto do
buffer (`attention_selected_q4_0`, até 2112 células), gate sigmoide
(`sigmoid_mul`) e saída. O estado QSA (K/V q4_0 + chaves do indexador) vive
em buffers persistentes por camada: `attach_qsa_state` envia o prefixo
válido na primeira vez e reusa nos passos seguintes, e `pull_device_state`
traz tudo de volta em um commit quando o CPU precisa (prefill em lote ou
queda para o caminho F1). O cache do host precisa ser q4_0
(`Qwen4Cache::new_with_dtypes(..., Q4_0, Q4_0)`); o `Runtime` escolhe q4_0
por padrão para o Qwen4 híbrido. Código novo em
`qwen4/device_forward/{qsa_plan,qsa_layer}.rs`, `plan/qsa.rs` e shaders
`attention_selected_q4_0`, `kv_write_q4_0`, `indexer_score`, `indexer_pool`,
`rms_norm_heads`, `rope_table_partial`, `sigmoid_mul`, `f16_bits` e
`common_math`; o `DevicePlan` ganhou as operações QSA com implementação
padrão de erro para backends sem plano.

Achados de paridade (o driver AMD reassocia com fast-math):
1. `lob_div(x, 127.0)` com denominador constante era dobrado em
   multiplicação pelo recíproco e errava empates da quantização Q8_0 da
   ativação por 1 ULP; o 127.0 passou a vir por parâmetro (`params.p[3]`).
2. Cadeias de FMA/somas (atenção, indexador, normas, conv, recorrência, HC) e
   o produto `(a*b)*(c*d)` de `gated_norm_heads` eram reassociados; os
   shaders materializam cada arredondamento com `lob_mul`/`lob_bar` (XOR com
   o zero de runtime).
3. O softmax da atenção QSA do CPU passou a usar o `exp` determinístico e
   `lob_recip` (os mesmos do shader) e a atenção escalar acumula com
   `mul_add`.
Testes novos travam isso bit a bit: `qsa_kernels_bits` (quantização Q8_0 com
empate, conv+SiLU, norma com gate e atenção q4_0 em formas reais),
`tests/plan_qsa.rs` (8 testes sintéticos no Vulkan), `plan_qwen4` (Q8_0 em
linhas fora do múltiplo de 8) e `qsa_plan` (camada QSA sintética no plano x
CPU, tolerância 1e-6).

Paridade medida (`target/qwen4-f3-probe.txt`, `qwen4_hybrid_probe` p16, 8
passos, ctx 128, 4 threads; `qwen4_hybrid_real`):

- oculto e logits idênticos bit a bit em 8/8 passos (`dif_oculto 0.000e0`,
  `dif_logits 0.000e0`), top-1 8/8 e top-4 8/8; prefill em lote idêntico
  (`0.000e0`);
- diagnóstico por camada (`qsa_plano_real`, após prefill de 16 tokens,
  posições 16 e 17): 40/40 camadas com diferença 0.000e0 contra o CPU; a
  camada QSA 3 etapa por etapa (q/gate/k/v, normas, IMRoPE, chaves do
  indexador, atenção, gate, saída) bit a bit em posições 0 e 1;
- único ponto não bit a bit: o `MatMulDense` dos pesos densos F16 do
  indexador (`q_proj`/`k_proj`, ~3e-7 relativo), que muda as pontuações em
  ~1e-6 relativo — só desempata blocos com margem desprezível quando o
  contexto passa de `top_k` blocos completos (posição ≥ 2048).

Desempenho (mediana [faixa], 8 passos intercalados; a máquina oscila muito,
o pareado é a leitura mais estável): híbrido **112,0 [94,0–210,4] ms/token**
contra 164,7 [137,0–211,5] ms/token do CPU; diferença pareada **−60,1
[−85,9; +45,3] ms**. Métricas do decode: 1298 despachos e 51 sincronizações
por token; cabeça (logits) 6,2 ms na GPU contra 19,5 ms no CPU; pré-carga
2,1 s (554 pesos, 2219 MiB, 0 expulsões). O ganho ainda é modesto porque a
MoE (0,63 GB de especialistas por token) e o PLE continuam no CPU — é o
escopo da F4.

Memória (teste `contexto_de_128k_cabe_no_dispositivo`, capacidade 131 072):
pico do dispositivo **4163 MiB** (pesos 2219 MiB + estado QSA 1520 MiB +
buffers), dentro dos 8 GiB com ~4 GiB de folga. Estado QSA em 128k nas 10
camadas: K/V q4_0 720 MiB (36 MiB de cada por camada), chaves cruas do
indexador em F32 640 MiB e agrupadas 160 MiB (a seção 4 contava só o KV).

**Decisão:** aceite cumprido (paridade bit a bit e 128k em 4163 MiB).
Seguir para a F4 (fronteira do MoE).

### F4: Fronteira do MoE
- Roteador e top-8; transferir o oculto ao CPU e devolver a saída.
- Sobrepor o CPU e a GPU onde as dependências permitirem.
- **Aceite:** decode ≥ 12 tok/s (marco intermediário).

**Resultado (31/12/2026):**

Implementação: o roteador e o especialista compartilhado saíram do CPU e
entraram no mesmo commit da camada (30 delta net + 20 QSA + 1 cabeça = 51
sincronizações por token, inalterado). O roteador usa a nova operação do
plano `mat_vec_dense_exact` (shader `dot_f32_rows`: 4 linhas por grupo de 32
threads, 8 vias FMA, redução na ordem do `dot_f32` AVX2 do CPU, cauda
escalar com `lob_mul`/`lob_bar`): logits idênticos bit a bit aos do CPU,
35–36 µs por camada contra 80 µs do primeiro shader (1 linha por grupo) e
~3,2 ms/token do produto no CPU. A seleção do top-8 continua no host
(`select_from_logits`), com a mesma regra do caminho CPU. O especialista
compartilhado roda no plano (`shared_expert_plan`: `gate`/`up` Q8_0,
`swiglu` e `down` Q8_0) e o host só aplica o gate (`shared_gate_scale`) e
soma a saída (`accumulate_shared`); o shader `swiglu` foi reescrito com
`common_math` (`lob_exp`, `lob_div`, `lob_mul`) para bater bit a bit com o
`swiglu_f32` AVX2 (fora de `silu(0)` com sinal de zero e de subnormais com
|x| > 87). O `mixed` desce para o CPU, os especialistas roteados
(`gate`/`up` IQ4_XS, `down` Q5_K) rodam no CPU em `forward_routed` e a
saída do compartilhado entra no combine adiado. Os pesos do roteador e do
especialista compartilhado entraram na pré-carga
(`MoeLayer::push_plan_weights` → `dense_gpu_weights`); sem isso eram
reenviados a cada passo e o decode caía para ~2 s/token por expulsões do
cache. `DevicePlan` ganhou `mat_vec_dense_exact` com implementação padrão
(delega para `mat_vec`). Testes novos: `plan_moe`
(`dot_f32_exato_bate_com_cpu_bit_a_bit` em (256,2048), (9,100) e (17,260);
`swiglu_do_plano_bate_com_cpu_bit_a_bit` em 512 e 2048).

Paridade (`qwen4_hybrid_probe` p16, 4 passos, ctx 128, 4 threads):
`dif_oculto 0.00e0` em 4/4 passos, top-1 4/4, top-4 4/4 e
`logits gpu x cpu: max |dif| 0.000e0`.

Desempenho (`qwen4_decode_bench` p16, 16 passos, 4 threads, ctx 256, 5
rodadas, mediana das rodadas): **82,7 [80,6–107,9] ms/token = 12,09 tok/s**
(mediana geral 82,7 [78,7–197,8]; tronco 76,9 ms; cabeça 5,6 ms). Antes da
F4 o mesmo bench dava 90,3 ms/token (11,07 tok/s; tronco 85,9 ms). A
máquina oscila muito com carga externa (janelas com o host ocupado deram
120–220 ms/token, e o caminho CPU degradou na mesma proporção); o número
acima é de janela limpa, e o probe na mesma janela dá 89,5 [79,6–185,0] ms
no híbrido contra 124,2 [110,5–148,3] ms no CPU. Perfil por token (limpo,
`LOBSTER_QWEN4_PROFILE=1`): atenção ~49 ms, MoE ~23 ms (`moegateup` ~14,
`moedown` ~9, `moerouter` 0,3, `moeshared` 0,02), PLE 1,7 ms, cabeça
0,3 ms + logits 5,6 ms. Memória: pré-carga 2,2 s (2426 MiB de pesos,
2435 MiB no dispositivo), pico 2755 MiB no bench.

Sobreposição: dentro do token a cadeia é estritamente sequencial — a saída
da MoE de uma camada é a entrada da próxima —, então o CPU fica com os
especialistas roteados (~0,59 GB/token, ~23 ms a ~26 GB/s de RAM) e a GPU
ociosa nesse intervalo; o que as dependências permitem hoje é só manter
roteador e especialista compartilhado no mesmo commit. É o alvo da F5
(especialistas das camadas 32–39 na VRAM livre e o que o perfil apontar).

**Decisão:** aceite cumprido (12,09 tok/s na mediana de 5 rodadas, margem
estreita; paridade bit a bit mantida). Seguir para a F5.

### F5: Meta de 17 tok/s
- Atacar o maior custo do perfil.
- Só então avaliar especialistas na VRAM livre: com o KV q4_0 são ~4,5 GiB,
  as 8 camadas maiores (32–39, Q5_K/Q6_K), 23% dos bytes de especialista.
- **Aceite:** decode ≥ 17 tok/s, sem MTP, mediana de 5 rodadas. Condicionada
  ao ganho de MoE do CPU definido no portão da F0 (≤ 36 ms/token).

**Resultado (31/12/2026):**

O maior custo do perfil da F4 era a atenção (~49 ms), e foi ela que cedeu.
Três mudanças, nesta ordem:

1. **Kernel Q8_0 do plano ~2× mais rápido** (`5ade6e9`): ativação quantizada
   em layout transposto por palavra, leituras de peso sem ramificação e
   rodadas de 32 blocos (1088 B/linha, dentro do L1). Medido: Q8_0
   12288×2048 de 206 µs para ~108–160 µs (166 GB/s em regime); decode de
   82,7 para 71,5 ms/token (**13,99 tok/s**).
2. **Desenrolos `rms_norm_grouped` (28→8 µs) e `delta_recurrence`
   (51→23 µs)** (`230a323`). Com os dois itens, janela limpa do mesmo bench:
   mediana 60,1 ms/token = **16,63 tok/s** (rodadas limpas 59,9–60,4).
3. **QSA em uma submissão por camada** (`72aa839`, com correção de compilação:
   faltava declarar `mod qsa_commit` e um tipo `Qwen4Block` inexistente era
   `TrunkBlock`): quando todos os blocos completos do indexador cabem no
   `top_k` (`blocks <= top_blocks`), a seleção é a identidade sobre o prefixo
   e a camada roda em uma submissão (`qsa_commit::single`); acima disso,
   duas (`two`), como antes. Sincronizações por token: **51 → 41**
   (3365 syncs em 80 tokens medidos contra 4165 antes).

Paridade (`qwen4_hybrid_probe` p16, 8 passos, ctx 128, no modo `single`):
oculto e logits idênticos bit a bit (`dif_oculto 0.00e0`,
`max |dif| 0.000e0`), top-1 8/8, top-4 8/8.

Desempenho (`qwen4_decode_bench` p16/g16, 4 threads, ctx 256, 5 rodadas,
duas execuções completas): mediana das rodadas **58,3 ms/token = 17,16 tok/s**
e **57,2 ms/token = 17,49 tok/s** (mediana geral 59,1/57,6 ms; tronco ~54 ms;
cabeça 3,3 ms). A rodada 0 sai sistematicamente mais lenta (73–75 ms); as
rodadas 1–4 ficam em 55–62 ms. Com 6 threads no CPU: sem ganho (58,4 ms) —
a MoE roteada não é limitada pelo número de threads nesse ponto. Perfil por
token (com `LOBSTER_QWEN4_PROFILE=1`, que infla o total): atenção ~25 ms,
MoE ~23,5 ms (`gateup` ~15, `down` ~9,5), PLE ~1,6 ms, cabeça ~3,3 ms;
despacho+sync ~31,5 ms/token incluindo a execução na GPU. Pico de memória
no bench: 2755 MiB.

**Decisão:** aceite cumprido no bench herdado da F4 (ctx 256), com margem
estreita (~2–3% sobre os 58,8 ms): janelas com carga externa derrubam a
mediana para ~14–15 tok/s, como já ocorria na F4. Os especialistas das
camadas 32–39 **não** foram para a VRAM: não foram necessários para a meta
e o `gate`/`up` deles é IQ4_XS, que o Vulkan ainda não tem (§3). O decode
em contexto de 128k não foi re-medido nesta fase (só a alocação, na F3);
acima de `top_blocks` a QSA volta às duas submissões e o custo do indexador
sobre todos os blocos entra no token — fica para a validação de uso real.

### F6: Uso real
- Reaproveitar o prefixo do KV entre turnos no servidor (inclui o estado recorrente da delta net).
- Prefill em lote no caminho híbrido.
- Teste de contexto longo com prefill parcial.
- **Aceite:** segundo turno de um chat não reprocessa o histórico.

A F6 não depende da GPU: o reaproveitamento pode começar antes, no CPU.

**Resultado (31/12/2026):**

Implementação: a sessão do runtime ganhou instantâneo de prefixo
(`Runtime::snapshot_prefix`/`restore_prefix`, `SessionPrefix`). O instantâneo
guarda o comprimento e, no Qwen4, o estado recorrente (delta net e PLE); o KV
do prefixo continua no próprio cache da sessão e as posições seguintes são
sobrescritas. No Qwen4 híbrido, `snapshot_prefix` traz o estado do dispositivo
antes da cópia com `Qwen4Model::sync_cache_to_host`; `restore_prefix` restaura
o estado recorrente e invalida as cópias do dispositivo para o próximo passo
reenviar o host. Llama e Gemma 4 ganharam `truncate` no cache para o mesmo
reuso sem estado recorrente.

O servidor (`lobster-server/src/prefix.rs`) guarda a última sessão de texto
pré-preenchida, os tokens do prompt e o instantâneo do fim do prompt. Quando o
novo prompt começa por esses tokens (turno seguinte do mesmo chat), o handler
restaura a sessão e manda ao runtime só o sufixo; o instantâneo da nova sessão
é tomado depois do prefill e antes da geração. Requisições com imagem e
prompts sem o prefixo guardado seguem com sessão nova. O `prefill` de texto
no handler passou a ser feito antes da geração (`generate_prefilled`), tanto
em JSON quanto em SSE.

No caminho híbrido, o prefill em lote já rodava no CPU (`step_batch`) depois de
`pull_device_state`; foi coberto por teste novo de lote depois de um decode no
plano. O teste de contexto longo adicionado (`qwen4_hybrid_real`, opt-in) usa
capacidade de 131 072, prefill em lote de 4096 tokens (ajustável por
`LOBSTER_QWEN4_PARTIAL_TOKENS`), simula três passos de geração no plano,
restaura o instantâneo do fim do prefixo e faz o prefill parcial do sufixo,
comparando com o prefill completo de referência.

Testes executados no ambiente sem os shards reais (portanto sem GPU):
`cargo test -p lobster-llm-models --test qwen4_prefix` (sintético, aprovado),
`cargo test -p lobster-llm-runtime --test prefix` (Llama sintético, aprovado),
`cargo test -p lobster-server --lib` (regra de escolha do prefixo e testes
existentes, 19 aprovados). Os dois testes opt-in novos de
`qwen4_hybrid_real` compilam, mas ficaram pendentes de execução por exigirem
`LOBSTER_QWEN4_SHARD1` e GPU Vulkan.

**Decisão:** aceite cumprido no caminho de sessão/servidor: o segundo turno
restaura o prefixo do prompt anterior e manda ao motor apenas o sufixo (o
teste de runtime confere `session.len()` e logits idênticos ao prefill
completo). A validação no servidor real com os shards do Qwen4 em contexto de
128k fica para quando o ambiente tiver os shards e a GPU.

### F7: MTP no Vulkan
- Levar o rascunho especulativo (`nextn`) ao plano residente, como as
  camadas QSA do tronco; o laço especulativo deixa de ser desligado no
  caminho híbrido.
- Aceitar o arquivo MTP separado (`mtp-Qwen4-35B-A3B-Q4_K.gguf`, só o bloco
  `blk.40`) via `--mtp-file` no CLI e no servidor, para modelos principais
  distribuídos sem o bloco embutido.
- **Aceite:** greedy com MTP igual ao greedy normal no híbrido (embutido e
  com arquivo separado); ganho de decode medido ou ausência registrada com
  números.

**Resultado (01/01/2027):**

Implementação: o passo de rascunho roda no plano em `device_forward/mtp_plan`
(+ `mtp_commit`, espelhando `qsa_commit`): `eh_proj` (`mat_mul`), HC
(`mix`/`combine`), QSA com KV q4_0 e indexador residentes nos buffers
persistentes do cache MTP (identificador próprio, camada `n_layers`),
roteador exato e especialista compartilhado no plano, especialistas roteados
no CPU e a cabeça HC própria numa segunda submissão — uma submissão por
token quando todos os blocos completos cabem no `top_k` e duas acima disso.
Os pesos densos do bloco entraram em `dense_gpu_weights` (sem eles seriam
reenviados a cada passo) e o cache MTP ganhou `device_id`/estado
sincronizável (`sync_mtp_cache_to_host`, como o estado do tronco). O laço
especulativo (`runtime/speculative`) passou a usar o par CPU/GPU do híbrido
em tudo — rascunho no plano, logits na GPU, verificação/replay em lote no
plano (`device_forward/batch_plan`: uma submissão por camada para o lote
inteiro, tokens encadeados na ordem das posições dentro do commit, com o
estado recorrente/QSA anexado uma vez por camada) e catch-up token a token
no plano (o estado QSA do MTP fica no dispositivo entre rodadas); só o lote
grande do prefill comum segue em chunks no CPU — e o bloqueio
`cpu_trunk.is_some()` saiu do
`can_use_qwen4_mtp`. Fora do híbrido (CPU puro) os métodos híbridos caem para
o caminho anterior, sincronizando antes de cada snapshot recorrente.
Carregamento: `Qwen4Model::from_gguf_with_mtp`/`Runtime::open_with_backend_and_mtp`
lêem o bloco `blk.40` de um segundo `GgufSet` quando informado (erro se o
arquivo separado não contiver o bloco), exposto como `--mtp-file` em
`generate`/`chat`/`bench`, no `lobster-server` e no exemplo
`bench_qwen4_mtp --backend vulkan --mtp-file`.

Paridade: teste unitário novo `mtp_plan` (modelo sintético à mão com
`head_dim` 64) compara o passo no plano com o CPU em 10 posições — os dois
caminhos de submissão, com `used_plan == true` —, o catch-up em lote após
`truncate` com o estado só no dispositivo e a continuação no CPU após
`sync_mtp_cache_to_host`. Os testes opt-in reais (`qwen4_mtp`, com os shards
UD) passam nos três modos: CPU, híbrido com o bloco embutido e híbrido com
`--mtp-file E:\mtp-Qwen4-35B-A3B-Q4_K.gguf` (Q4_K avulso sobre o tronco UD),
sempre com os mesmos tokens greedy do caminho normal, com e sem logprobs.

Desempenho (`bench_qwen4_mtp --backend vulkan`, prompt de 12 tokens, 48
tokens, 4 threads; `off` é o decode híbrido sem MTP no mesmo processo):
rodada limpa **off 16,9 tok/s contra MTP 4,68 tok/s** com o bloco embutido
(aceitação 20/28) e **off 16,92 contra MTP 4,49 tok/s** com o arquivo
separado Q4_K (aceitação 20/28). Cortar as sincronizações pela metade (41
por lote em vez de 41 por token) não moveu a agulha: o custo restante é a
MoE roteada no CPU por token e a sincronização do estado recorrente/QSA
para o snapshot de rollback a cada rodada. A verificação em lote no CPU
mediu um pouco melhor (6,65 tok/s no arquivo separado), mas relê os densos
da RAM e tira o ciclo do dispositivo. Como no CPU, **não há ganho
consistente medido** nesta configuração (rascunho padrão 1); o MTP segue
opt-in e desligado por padrão.

**Decisão:** aceite cumprido na paridade (os três modos concordam) e o ciclo
inteiro do MTP roda no Vulkan, com verificação em lote no plano; o ganho
não veio — os próximos gargalos são a MoE roteada no CPU e o pull de estado
por rodada.

## 6. Paridade

- Top-1 igual em pelo menos 90% das posições.
- Conjunto de top-4 igual em 100%.
- Toda troca de top-1 com margem menor que 1,0 logit.

## 7. Riscos

- **Sincronização:** 40 camadas com MoE significam muitas idas e voltas por token. É o maior risco.
- **Banda:** os especialistas continuam na RAM.
- **Critério de saída:** se o híbrido não superar o CPU após a F4, registrar a decisão e manter o Qwen4 no CPU.

## 8. Fora do escopo

Ganho consistente do MTP no híbrido (MoE roteada fora do plano e pull de
estado por rodada), multimodal, 1M como meta de uso, WGPU para Qwen4.

## 9. Docs a atualizar junto

Atualizados em 31/12/2026 junto com a F3 e a F4:

- `README.md` e `README_PTBR.md`: limitação do Qwen4 reescrita (caminho
  híbrido Vulkan + CPU com roteador e especialista compartilhado no plano,
  prefill em lote no CPU, decode ~12 tok/s).
- `FUTURO.md` (Fase 11): estado e pendências reais (template, prefill em lote
  e kernels Q5_K/IQ4_XS já feitos; resta a F5–F6 deste plano, PLE e
  especialistas roteados no dispositivo).
- `vulkan-aprimoramento.md` (Fase 3): aponta para este plano e registra que
  F1–F4 foram cumpridas.

Atualizados junto com a F5 (31/12/2026):

- `README.md` e `README_PTBR.md`: decode híbrido ~17 tok/s (ctx 256).
- `FUTURO.md` (Fase 11): F5 cumprida sem especialistas na VRAM; resta a F6 e
  a medição em contexto longo.
- `vulkan-aprimoramento.md` (Fase 3): F1–F5 cumpridas, decode ~17 tok/s.

Atualizados junto com a F6 (31/12/2026):

- `README.md` e `README_PTBR.md`: servidor reusa o prefixo do último turno de
  chat; decode híbrido segue ~17 tok/s (ctx 256).
- `FUTURO.md` (Fase 11): F6 cumprida (reuso de prefixo no servidor, prefill em
  lote no híbrido coberto por teste e teste opt-in de prefill parcial em 128k).
- `vulkan-aprimoramento.md` (Fase 3): F1–F6 cumpridas.

Atualizados junto com a F7 (01/01/2027):

- `README.md` e `README_PTBR.md`: MTP opt-in também no híbrido Vulkan e
  `--mtp-file` (arquivo MTP separado) no CLI/servidor, sem ganho medido.
- `vulkan-aprimoramento.md` (Fase 3): F7 registrada (rascunho MTP no plano,
  arquivo separado via `--mtp-file`, sem ganho consistente).
