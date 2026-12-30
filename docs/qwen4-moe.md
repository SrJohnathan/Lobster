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
- **Aceite:** decode ≥ 17 tok/s, sem MTP, mediana de 5 rodadas.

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
