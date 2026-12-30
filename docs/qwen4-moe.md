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
