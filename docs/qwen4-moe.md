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
| MTP | Pronto, opcional, sem ganho consistente no CPU |
| KV `f32`/`q8_0`/`q4_0`, chaves do indexador em F16 | Pronto no host |
| `--batch`/`--ubatch`, CLI e servidor | Pronto |
| Cache de repack dos especialistas | Opcional, sem ganho medido |
| Vulkan: Q5_K, `mat_vec_group`, `mat_mul_group`, plano residente (Gemma 4) | Base reaproveitável |

Referência de CPU (4 threads em P-cores):

| Medida | Lobster | llama.cpp |
|---|---|---|
| Decode | 5,8–6,3 tok/s | 6,2–6,8 tok/s |
| Prefill, prompt 128 | 31,6–33,3 tok/s | 32,9–34,0 tok/s |

## 3. O que não existe

- Forward do Qwen4 no Vulkan.
- Vulkan: IQ4_XS, IQ4_NL, `mat_vec_many`, `mat_mul_id`.
- Vulkan: operações de HC, delta net, QSA/indexador e PLE.
- KV quantizado ou F16 **na VRAM** (hoje os buffers do dispositivo são F32).
- Reaproveitamento do KV entre requisições no servidor (cada uma abre sessão nova).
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

### F3: QSA e KV no dispositivo
- Atenção completa, indexador, IMRoPE por seções.
- KV q4_0 (4 bits) na VRAM (0,81 GiB em 128k; ver seção 4).
- **Aceite:** paridade e contexto de 128k sem estourar os 8 GB.

### F4: Fronteira do MoE
- Roteador e top-8; transferir o oculto ao CPU e devolver a saída.
- Sobrepor o CPU e a GPU onde as dependências permitirem.
- **Aceite:** decode ≥ 12 tok/s (marco intermediário).

### F5: Meta de 17 tok/s
- Atacar o maior custo do perfil.
- Só então avaliar especialistas na VRAM livre: com o KV q4_0 são ~4,5 GiB,
  as 8 camadas maiores (32–39, Q5_K/Q6_K), 23% dos bytes de especialista.
- **Aceite:** decode ≥ 17 tok/s, sem MTP, mediana de 5 rodadas. Condicionada
  ao ganho de MoE do CPU definido no portão da F0 (≤ 36 ms/token).

### F6: Uso real
- Reaproveitar o prefixo do KV entre turnos no servidor (inclui o estado recorrente da delta net).
- Prefill em lote no caminho híbrido.
- Teste de contexto longo com prefill parcial.
- **Aceite:** segundo turno de um chat não reprocessa o histórico.

A F6 não depende da GPU: o reaproveitamento pode começar antes, no CPU.

## 6. Paridade

- Top-1 igual em pelo menos 90% das posições.
- Conjunto de top-4 igual em 100%.
- Toda troca de top-1 com margem menor que 1,0 logit.

## 7. Riscos

- **Sincronização:** 40 camadas com MoE significam muitas idas e voltas por token. É o maior risco.
- **Banda:** os especialistas continuam na RAM.
- **Critério de saída:** se o híbrido não superar o CPU após a F4, registrar a decisão e manter o Qwen4 no CPU.

## 8. Fora do escopo

MTP (revisitar após a F5), multimodal, 1M como meta de uso, WGPU para Qwen4.

## 9. Docs a atualizar junto

- `README.md` e `README_PTBR.md`: ainda dizem que o prefill do Qwen4 é sequencial e o decode escalar.
- `FUTURO.md` (Fase 11): lista como faltando itens já feitos.
- `vulkan-aprimoramento.md` (Fase 3): apontar para este plano.
