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

Cada token de decode lê cerca de 2,3 GB de pesos: 1,77 GB densos (Q8_0) e 0,57 GB de especialistas. Com RAM a 2667 MHz em dois canais (teto teórico perto de 42 GB/s), o CPU sozinho ficaria limitado a cerca de 18 tok/s **no melhor caso teórico**. Para chegar a 17 tok/s na prática, os densos precisam ir para a GPU.

Divisão proposta:

- **GPU:** densos, atenção, delta net e cabeça de saída.
- **CPU:** especialistas e PLE (leitura por linha).

VRAM em 128k, só para o KV das 10 camadas do tronco:

| KV | Tamanho | Com os 1,77 GB densos |
|---|---|---|
| F32 | ~5,8 GB | ~7,5 GB, não cabe com folga |
| F16 | ~2,9 GB | ~4,7 GB, cabe |

Portanto, KV F16 ou quantizado no dispositivo é requisito para os 128k.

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
no CPU):

| Parcela | Bytes/token | Base medida | ms/token |
|---|---:|---|---:|
| Especialistas + roteador + compartilhado no CPU | 0,763 GB | perfil `moe` 48 ms hoje (~16 GB/s) | 44–48 |
| Idem, no teto de RAM medido | 0,763 GB | 27,7 GB/s | 27,5 |
| Idem, na taxa do compartilhado | 0,763 GB | 33 GB/s | 23,1 |
| Densos (projeções + cabeça) na GPU | 1,77 GB | mat_vec Q8_0 106 GB/s | 16,7 |
| Idem, a 148 GB/s | 1,77 GB | mat_vec f32 | 12,0 |
| PLE no CPU | — | perfil | ~2 |
| Sincronizações (40 camadas) | — | 0,07–0,14 ms cada | 3–6 |
| **Total hoje** | | | **66–73 → 14–15 tok/s** |
| **Total com MoE a 27,7 GB/s** | | | **50–53 → 19–20 tok/s** |
| **Total com MoE a 33 GB/s e GPU a 148 GB/s** | | | **40–43 → 23–25 tok/s** |

**Decisão (portão da F0):** com os componentes atuais a estimativa passa de
59 ms (66–73 ms, ~14–15 tok/s), e o híbrido do llama.cpp medido corrobora
(91–106 ms, 9,5–11 tok/s). A divisão continua sendo a única que cabe nos 8 GB
com KV F16 em 128k: densos 1,77 GB + KV 2,9 GB = 4,7 GB; os ~3 GB livres
comportam só ~5 das 40 camadas de especialistas (~12% dos bytes, ~6 ms). A
meta de 17 tok/s (59 ms) fica **condicionada** a baixar o MoE do CPU de 44–48
ms para ≤ 36 ms (≥ 21 GB/s efetivos em 0,763 GB): a banda de RAM medida
(27,7 GB/s com 4 threads, 28,8–30,7 GB/s com 6–16) e o compartilhado a
33 GB/s mostram que o espaço está nos kernels/threads dos especialistas, não
na memória. Ações para F1/F4: no híbrido o CPU só roda MoE, então 6–8 threads
passam a ser viáveis; agrupar os `mat_vec` dos 8 especialistas (padrão do
`mat_vec_many`/`mat_mul_id` do CPU) para chegar perto da taxa do
compartilhado. A F4 (≥ 12 tok/s) segue como marco intermediário; a F5 só
fecha 17 tok/s com esse ganho.

### F1: Protótipo híbrido mínimo
- Só os produtos densos grandes da delta net e a cabeça na GPU.
- **Aceite:** ganho medido sobre o CPU. Sem ganho, parar e investigar a sincronização.

### F2: Delta net e HC residentes
- Projeções, `mix`/`combine` e recorrência no plano Vulkan.
- **Aceite:** top-1 igual ao CPU; menos sincronizações por token que na F1.

### F3: QSA e KV no dispositivo
- Atenção completa, indexador, IMRoPE por seções.
- KV F16 na VRAM.
- **Aceite:** paridade e contexto de 128k sem estourar os 8 GB.

### F4: Fronteira do MoE
- Roteador e top-8; transferir o oculto ao CPU e devolver a saída.
- Sobrepor o CPU e a GPU onde as dependências permitirem.
- **Aceite:** decode ≥ 12 tok/s (marco intermediário).

### F5: Meta de 17 tok/s
- Atacar o maior custo do perfil.
- Só então avaliar especialistas na VRAM livre (IQ4_XS e Q5_K).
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
