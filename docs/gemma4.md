# Gemma 4 E2B

O caminho inicial cobre o Gemma 4 denso E2B em CPU, com pesos GGUF Q4_K_M.
O forward usa atenção causal local/global, KV compartilhado, RMSNorm por cabeça,
GELU, embeddings por camada e softcap dos logits. A tabela PLE Q5_K é consultada
diretamente no arquivo mapeado.

## Texto

```powershell
cargo run --release -p lobster-cli -- generate E:\gemma-4-E2B-it-Q4_K_M.gguf --prompt "The capital of France is" --temp 0 --max 12 --context 64 --threads 4
cargo run --release -p lobster-cli -- chat E:\gemma-4-E2B-it-Q4_K_M.gguf --message "Olá" --context 128 --threads 4
```

## Imagem

```powershell
cargo run --release -p lobster-cli -- generate E:\gemma-4-E2B-it-Q4_K_M.gguf --prompt "<image>What color is the image?" --mmproj E:\mmproj-F16-gemma.gguf --image foto.png --temp 0 --max 16 --context 512 --threads 4
```

O CLI envolve automaticamente o prompt multimodal do Gemma 4 no template de
conversa (`<|turn>user ... <turn|>\n<|turn>model\n`) quando o texto ainda não
traz as tags `<|turn>`/`<turn|>`; um prompt já formatado é usado como está.
O marcador `<image>` é substituído pelo encoder visual e pelos delimitadores
nativos do Gemma. JPEG e PNG são aceitos. O redimensionamento usa grade alinhada
ao pooling 3×3 e orçamento visual de até 280 tokens. A capacidade do contexto
deve incluir os tokens visuais e a geração.

## Validação e limites

O E2B Q4_K_M foi carregado com o mmproj F16 local. O prompt textual
`The capital of France is` produziu ` Paris.` no Lobster e no llama.cpp
`0fd7adf`. Uma imagem PNG vermelha gerou `The image is **red**.` no Lobster.
O executável multimodal de referência encerrou com erro no Windows após um aviso
de inicialização do áudio, portanto a paridade numérica visual permanece pendente.

O prefill Gemma usa `forward_batch` em chunks de até 128 tokens (GEMMs em lote,
configurável via `LOBSTER_PREFILL_CHUNK`);
o decode é incremental, um token por vez. O cache mantém também o histórico
das camadas locais e pode consumir memória significativa em contextos longos.
Áudio Gemma 4, modelos MoE e variantes sem PLE ainda não estão implementados.
A aceleração específica de GPU permanece sem validação. A implementação usa o
perfil visual `gemma4v`.

## Desempenho e perfil no CPU

Benchmark no Gemma 4 E2B Q4_K_M (Windows, i5-13400F, 6 threads P-core,
afinidade `0x555`, prioridade alta, KV F32). O llama.cpp (`0fd7adf`,
AVX-VNNI, `--repack 1`, `-fa off`, `-ctk f32 -ctv f32`, `-ngl 0`) foi medido
com `llama-bench -p 512 -n 32 -r 2`; o Lobster com `bench_gemma4` e
`bench_decode_tmp` (rodadas alternadas na mesma janela). As ferramentas usam
tokens sintéticos diferentes (o llama-bench tem seed própria), então a
comparação é aproximada.

Janela de 26/12/2026 (máquina com carga de fundo variável; o decode usa a
mediana de 7 rodadas alternadas e o prefill a mediana da mesma coleta):

| Teste | Lobster | llama.cpp | Razão |
| --- | ---: | ---: | ---: |
| prefill 512 | **~615 tok/s** (mediana 832 ms) | 392,9 tok/s | 1,57× |
| decode 32 (após prompt 512) | **~17–18,3 tok/s** | 15,76 tok/s | ~1,10–1,16× |

Em janelas mais silenciosas o Lobster já mediu ~700 tok/s de prefill e
~18,3 tok/s de decode (A/B interno: 1751 ms contra 1796 ms para 32 tokens,
mediana de 3 rodadas). Números absolutos de llama.cpp variam entre janelas
(uma coleta anterior tinha 565 tok/s de prefill e 16,0 de decode); compare
apenas medições da mesma janela. O decode está próximo do teto de banda de
memória do host (~30 GB/s com 6 threads; o decode lê ~1,35 GB de pesos por
token, o que dá um piso de ~45 ms/token ≈ 22 tok/s).

O último token greedy dos prompts sintéticos ficou idêntico entre repack
Q6_K ligado/desligado, VNNI Q4_K/Q6_K ligado/desligado e caminho bruto sem
repacks (`ultimo_token` 106, 215107 e 101 para prompts 16, 64 e 512 com
geração 1).

### A/B de Q4_K VNNI e Q6_K 8×8

- **Q4_K GEMM4 AVX-VNNI por padrão**: `vpdpbusd` + escalas i32 (`mullo_epi32`),
  com fallback AVX2/FMA (`LOBSTER_Q4_K_VNNI=0`). No `bench_matmul` (6144×1536,
  6 threads, lotes 1/4/16), o lote 4 ficou ~0,058–0,061 ms contra
  ~0,071–0,075 ms no AVX2; no lote 16, ~0,213–0,229 ms contra ~0,276–0,284 ms.
  No Gemma 4 completo com prompt 512, desligar Q4_K VNNI levou o prefill de
  ~4,3 s para ~4,8 s (~11%).
- **Q6_K repack 8×8 expandido** (`q6_k_8x8.rs`, 2192 bytes por bloco de
  8 linhas × 256 colunas contra 1680 brutos, +30,5%): `d` F16, escalas i8 por
  grupo de 16 colunas e quants de 6 bits expandidos para bytes na ordem de 4
  colunas, com GEMM4 AVX-VNNI (`LOBSTER_Q6_K_VNNI=0` força AVX2) e cauda de
  lote completada com GEMM4. Na carga do Gemma 4: 206 pesos repackados,
  1325,6 MB (182 e 1062,3 MB sem o Q6_K). No prompt 512 (mediana de 3),
  desligar o repack Q6_K (`LOBSTER_Q6_K_REPACK=0`) levou o prefill de
  ~4,5 s para ~5,0 s (~10%); desligar Q6_K VNNI (1 rodada) deu ~4,4 s contra
  ~4,3 s (~3%). No decode, `mat_vec` Q6_K continua no kernel bruto porque o
  bloco expandido tem mais bytes: em 24 chamadas por token, o repack ficou
  ~446–489 µs/chamada contra ~345–429 µs no bruto (por isso o decode não usa
  o repack Q6_K).

### Otimizações aplicadas

1. **Prefill em lote**: `Gemma4Model::forward_batch` processa chunks de até 128
   tokens com `mat_mul` (GEMM) para todos os produtos lineares, normas/RoPE/
   GELU por token e `attention_batch_windowed` sobre o cache KV contíguo.
2. **`mat_vec` denso F32/F16 em AVX2 + pool** (`dense_vec.rs`, limiar de 200
   mil operações): `inp_gate` e `proj` caíram de ~392 µs para ~56–74 µs por
   chamada (7×); a projeção PLE (`per_layer_model_proj`, 55 MB F32) de
   ~4,7 ms para ~2 ms.
3. **Atenção AVX2 + paralela por cabeças**: novos métodos no contrato
   `Backend` (`attention_windowed` e `attention_batch_windowed`, com fallback
   escalar no host para backends sem kernel próprio); o cache KV do Gemma 4
   virou tensores contíguos `[n_kv, capacity, head_dim]` e usa o kernel do
   backend. A atenção caiu de ~1,5 ms/token (ctx ~50) para ~0,4–0,5 ms e de
   ~18 ms/token (ctx 260) para ~2,3 ms/token.
4. **RoPE e GELU vetorizados**: frequências pré-computadas na carga e seno/
   cosseno calculados uma vez por posição e reutilizados entre cabeças e
   camadas (RoPE ~1,2 → ~0,03 ms/token); GELU em AVX2 (~2,9 → ~0,3 ms/token).
5. **Menos alocações/cópias**: normas das camadas guardadas como `Vec<f32>`
   (sem `to_f32` por chamada), `LinearWorkspace` reutiliza tensores de
   entrada/saída por comprimento, `TokenScratch` reaproveita os buffers do
   token (q/k/v, ativações, seno/cosseno) e `Tensor::into_f32` move os dados
   sem cópia.
6. **GEMMs K-quant com VNNI**: Q4_K 8×8 e Q6_K 8×8 expandido usam
   `vpdpbusd` por padrão no prefill (com fallback AVX2+FMA e seleção em
   runtime); o Q6_K repackado é preparado na carga/preload junto com Q4_K e
   Q8_0 no orçamento único de memória. O decode mantém Q4_K repackado e Q6_K
   bruto, que foi medido mais rápido para um token (ver A/B acima).
7. **Poda de camadas KV compartilhadas no prefill**: camadas que reutilizam o
   KV de uma camada de origem pulam o recálculo de K/V no `forward_batch`,
   como no llama.cpp.
8. **Atenção de decode dividida por posições** (`attention_split.rs`): no
   decode MQA/GQA, cada worker processa uma faixa de posições KV para todas as
   cabeças do grupo, carregando cada linha de K/V uma única vez; a atenção de
   decode caiu de ~3,1 para ~1,9 ms/token.
9. **Projeções de decode agrupadas** (`mat_vec_group`): `q+k+v` (camadas com
   KV próprio) e `gate+up` (FFN) saem em um único despacho do pool por
   camada, reduzindo barreira e relendo a entrada uma vez.
10. **Softcap de logits vetorizado** (`simd/softcap.rs`): `cap * tanh(v/cap)`
    sobre os 262 mil logits usa `exp` AVX2 + série para `|x| < 0,25`, com erro
    absoluto < 1e-6 contra a referência escalar.
11. **Pesos PLE compactados em F16**: `per_layer_model_proj` (BF16 no GGUF) e
    `inp_gate`/`proj` (F32 no GGUF, mas valores BF16-exatos) são guardados em
    F16 quando todos os valores são finitos e cabem na faixa F16 (subnormais
    erram no máximo 2^-25). Isso corta ~82 MB do tráfego por token (~1,4
    ms/token no decode) e o `mat_mul` em lote ganhou um microkernel F16
    bloqueado (`dense_batch_f16.rs`, 4 linhas × 2 tokens com `vcvtph2ps`) que
    mantém o prefill ~10% mais rápido que os pesos F32.

### Perfil por operação (decode, 6 threads)

Exemplo `bench_gemma4` (perfil opt-in com `LOBSTER_GEMMA4_PROFILE=1` ou
`gemma4_profile_enable`; o `TimingBackend` mede as chamadas ao backend e os
contadores do modelo medem a matemática própria). Valores aproximados por
token, prompt 512, geração 16, 6 threads, janela silenciosa:

| Categoria | ms/token | Fração |
| --- | ---: | ---: |
| `mat_vec_group` Q4_K (50 chamadas: `q+k+v` de 15 camadas + `gate+up` de 35) | ~22,6 | ~40% |
| output `token_embd` Q4_K (1 chamada, 226 MB) | ~8,1 | ~14% |
| `ffn_down` Q6_K (17 chamadas) | ~7,4 | ~13% |
| `ffn_down` Q4_K (18 chamadas) | ~5,6 | ~10% |
| `attn_output` Q4_K (35 chamadas) | ~3,0 | ~5% |
| `inp_gate` + `proj` F16 (70 chamadas) | ~2,0 | ~3,5% |
| `attn_q` Q4_K (20 camadas sem KV próprio) | ~1,7 | ~3% |
| atenção (backend AVX2 dividida por posições) | ~1,9 | ~3,4% |
| `per_layer_model_proj` F16 (1 chamada, 27,5 MB) | ~0,9 | ~1,6% |
| RMSNorm/GELU/RoPE/cópias | ~0,5 | <1% |
| resto (argmax sobre 262 mil logits, softcap vetorizado) | ~1,5 | ~2,6% |

Os produtos lineares das camadas somam ~75% do decode; o output `token_embd`
(226 MB de pesos Q4_K lidos por token) é ~14% sozinho. As operações grandes
rodam a ~26–28 GB/s, próximo do pico medido de ~30 GB/s com 6 threads.

Em contexto maior, a atenção cresce com o comprimento da janela (camadas
locais limitam a 512 posições; as globais leem todo o cache).

### Onde ainda há espaço

**Decisão (26/12/2026):** a otimização de decode no CPU está suspensa neste
ponto. O decode está próximo do teto de banda de memória do host: com ~1,35 GB
de pesos lidos por token e ~30 GB/s de pico, o piso teórico é ~45 ms/token
(~22 tok/s) e a medição atual fica em ~55 ms/token (~18 tok/s), ou seja, ~93%
do pico medido. As grandes operações (group `q+k+v`/`gate+up`, `ffn_down`,
output `token_embd`, PLE) já rodam a ~26–28 GB/s. As opções restantes são
estruturais, de ganho incerto e cada uma exige avaliação própria; ficam
registradas como trabalho futuro:

1. **KV cache em F16**: a atenção lê ~55 MB/token de KV F32; em F16 cairia
   para ~27 MB (~1 ms/token), mas altera a numeração do cache e precisa de
   validação de paridade numérica.
2. **GEMV Q4_K com AVX-VNNI** (`vpdpbusd` no kernel de um token, hoje só o
   GEMM usa VNNI): reduz instruções, mas o caminho já está limitado por
   banda, não por computação.
3. **Prefill**: já está ~1,6× à frente do llama.cpp; tiles maiores e o Q8
   cache de ativações cobrem a maior parte do ganho restante.

Reprodução:

```sh
cargo run --release -p lobster-llm-runtime --example bench_gemma4 -- E:\gemma-4-E2B-it-Q4_K_M.gguf 16 8 64 6 3
```

## Encoder visual (mmproj) e servidor multimodal (30/12/2026)

O encoder visual Gemma 4 (`lobster-llm-vision`) foi otimizado com atenção
SIMD AVX2+FMA paralela por tokens (pool de threads do `lobster-core-cpu`),
tabela RoPE pré-calculada, reutilização de buffers e menos cópias. O Vulkan
ganhou produtos matriciais com leitura de F16 nativo nos shaders, sem cache
LRU e com buffer transitório do peso liberado após a operação.

O runtime escolhe o backend do encoder pelo backend do modelo (CPU → CPU; GPU
→ GPU). `--vision-backend cpu|gpu` força a escolha no CLI e no servidor; se o
encoder falhar na GPU, o runtime cai para o CPU com uma linha de aviso.

O `lobster-server` aceita `--mmproj <arquivo>` e `content` como lista de
partes (`text` e `image_url` com data URL PNG/JPEG em base64, uma imagem por
requisição; URL http é rejeitada). O prompt é montado com o template do
modelo, validado contra o contexto e gerado em JSON ou streaming.

### Medição do encoder

Régua: `powershell -NoProfile -File scripts/bench-vision-gemma4.ps1 -Rounds 3`
(imagem `vendor/irom man.png`, mmproj F16 do Gemma 4 E2B, `--max 1 --context
1024`). O tempo de encode vem de `LOBSTER_VISION_PROFILE=1`; o tempo de parede
inclui carga do modelo e forward/geração.

| Backend | Antes (29/12/2026) | Depois (30/12/2026, régua) |
|---|---|---|
| CPU | 76,06 s (atenção 71,52 s) | mediana 26,66 s [15,99–42,26]; medição anterior em máquina mais calma: 7,15 s (atenção 4,81 s) |
| Vulkan | 168,4 s de perfil (spec: ~120 s total) | mediana 10,16 s [10,04–37,05]; pico de RAM 2.401 MB |

Pico de RAM da régua: 3.663 MB (CPU) e 2.401 MB (Vulkan). O encoder não usa o
cache LRU de pesos e não deixa pesos residentes na VRAM. O pico de VRAM do
encoder é medido pelo contador de alocação do backend Vulkan
(`Backend::device_memory_stats`, com reset de pico no início do encode e
`LOBSTER_VISION_PROFILE=1` imprimindo `vram_peak_mb`/`vram_alloc_mb`): nas 3
rodadas da última coleta deu 50,4 MB de pico em buffers lógicos de dispositivo
acima da base e 64,0 MB de memória efetivamente alocada via `vkAllocateMemory`
acima da base (uma laje de 64 MiB). O staging host-visível não entra na conta e
o backend CPU não rastreia VRAM. A variação alta dos tempos da régua reflete a
carga da máquina no momento da coleta; as medianas ficam muito abaixo da base.

Validação com a imagem do vendor: descrições coerentes, como "The image shows
a close-up of the Marvel's Iron Man suit" (CLI CPU), "Esta es una captura de
pantalla de un video, probablemente un..." (servidor, espanhol) e "A imagem
mostra um **trailer oficial do filme \"Marvel's Iron Man\"**." (CLI, prompt
"<image>Responda em português. O que aparece na imagem?"). O prompt longo em
português antes retornava vazio no CLI bruto porque o texto chegava sem o
template de conversa do Gemma 4; agora o CLI aplica o template automaticamente
quando o prompt multimodal não traz as tags. A inserção de tokens e embeddings
não mudou.

## MTP (assistant Gemma 4)

O assistant MTP acelera o decode greedy em rodadas de rascunho e verificação.
As mudanças de 01/01/2027 (argmax no dispositivo, correção dos kernels Q4_K/Q6_K
em lote e embedding do alvo dentro do plano) e os benchmarks antes/depois estão
em [gemma4-mtp.md](gemma4-mtp.md). Use `LOBSTER_GEMMA4_MTP_STATS=1` para ver os
tempos de prefill, draft, verify e aceitação.
