# Notas sobre shaders GPU: Lobster × llama.cpp/ggml

Anotações de engenharia sobre o catálogo de shaders dos backends GPU do Lobster
e a comparação com o `ggml-vulkan` do llama.cpp. O objetivo é registrar por que
o llama.cpp tem centenas de arquivos de shader e por que o Lobster começa com
poucos, sem confundir tamanho do catálogo com maturidade ou desempenho.

## Catálogo atual do Lobster

Os backends `lobster-core-vulkan` e `lobster-core-wgpu` mantêm cópias
independentes dos shaders WGSL (11 originais + `kv_append` + variantes
especializadas Q4_K e Q6_K):

| Shader | Uso |
|---|---|
| `mat_mul_dense` | `mat_vec` e `mat_mul` com pesos densos F32/F16 (convertidos para F32 no host) |
| `mat_mul_quant` | `mat_vec` e `mat_mul` com pesos quantizados (Q8_0/Q4_0; fallback genérico) |
| `mat_mul_q4_k` | `mat_vec` e `mat_mul` especializados para Q4_K |
| `mat_mul_q6_k` | `mat_vec` e `mat_mul` especializados para Q6_K |
| `kv_append` | append de K/V no KV cache persistente (WGPU) |
| `rms_norm` | `rms_norm` e `rms_norm_batch` |
| `rope` | `rope` e `rope_batch` (Normal e Neox) |
| `swiglu` | `swiglu` |
| `add` | `add` |
| `add_bias` | `add_bias_in_place` |
| `embedding_dense` | `embedding` e `embedding_batch` com tabela densa |
| `embedding_quant` | `embedding` e `embedding_batch` com tabela quantizada |
| `attention_scores` | primeira fase da atenção causal (pontuações) |
| `attention_output` | segunda fase da atenção causal (softmax + soma ponderada) |

### Quantização nos shaders

Os shaders `mat_mul_quant.wgsl` e `embedding_quant.wgsl` atendem os quatro
formatos implementados hoje no Lobster, escolhidos por `dtype` em `params`:

| `dtype` | Formato |
|---|---|
| `0` | `Q8_0` |
| `1` | `Q4_0` |
| `2` | `Q4_K` |
| `3` | `Q6_K` |

Os bytes brutos dos blocos são enviados para a GPU e decodificados bloco a
bloco dentro do shader, sem expandir a matriz para F32. Q4_0 e Q4_K têm
decodificadores próprios (`dot_q4_0`/`dot_q4_k` no produto e
`decode_q4_0`/`decode_q4_k` no embedding), mas compartilham o mesmo pipeline
genérico por meio de um `if` sobre `dtype`.

### Estratégia atual

- Orientada primeiro a **correção e cobertura de testes** contra o backend CPU.
- Um layout universal de descritores: binding `0` = parâmetros (`array<u32,16>`,
  64 bytes) e bindings `1..4` = até quatro buffers de tensor.
- `mat_mul_quant.wgsl` divide o trabalho em chunks de 32 valores (um bloco
  Q8_0/Q4_0 ou 1/8 de bloco Q4_K/Q6_K): cada thread consome chunks com passo
  64, o grupo reduz no final e todas as threads trabalham mesmo em linhas com
  poucos blocos de 256 valores. Pesos são lidos em palavras de 32 bits (com
  leitura little-endian segura para blocos desalinhados) e a entrada em
  `vec4<f32>`. Ainda não há especialização por formato, `coopmat` ou subgrupos.
- Vulkan: shaders WGSL traduzidos para SPIR-V 1.0 no `build.rs` com `naga`
  (Rust puro), sem `glslc`/`glslang`. A execução usa Vulkan nativo via `ash`.
  Temporários e pesos ficam em memória `DEVICE_LOCAL` (fallback host-visível
  quando ausente); uploads e readbacks passam por staging host-visível com
  cópias e barreiras explícitas. Isso corrigiu um `ERROR_DEVICE_LOST` no RX
  7600: com buffers de trabalho host-visíveis, um despacho Q6_K de `ffn_down`
  levava ~2,8 s e estourava o TDR do Windows (~2 s). Temporários e stagings
  são reutilizados de um pool (limite de 64 MiB, staging com mapeamento
  persistente) e pesos grandes são enviados em blocos de 4 MiB com dois
  stagings/fences em pipeline. Um plano de execução residente (`DevicePlan`)
  mantém ativações e KV cache na GPU durante todo o forward e grava todos os
  despachos/cópias em um único command buffer com um único fence; apenas
  logits e os K/V novos voltam ao host. Os pesos são pré-carregados em lote na
  carga do modelo (blocos de 16 MiB, dois stagings/fences) e os buffers de K/V
  ficam persistentes no dispositivo por sessão/camada (`attach_kv_cache`),
  evitando reenviar o cache inteiro a cada forward.
- WGPU: os mesmos shaders WGSL são compilados pelo próprio `wgpu`, com pool
  de buffers temporários, plano residente (um `CommandEncoder`/submit, bind
  groups por despacho, parâmetros em buffer alinhado, readback único), KV cache
  persistente por sessão/camada (com orçamento LRU de 512 MiB), shader
  `kv_append.wgsl` para append dentro do mesmo passe de computação, cache de
  bind groups entre forwards e pré-carga de pesos com `write_buffer` + `poll`.
- Ambos usam um cache LRU persistente de pesos somente leitura, indexado por
  `Tensor::content_id()` e limitado a 1 GiB por padrão (`new_with_weight_budget`
  ajusta), para não reenviar os pesos a cada camada/token. Acertos não fazem
  upload; as métricas expõem acertos, misses, evicções e bytes em cache.
- Pesos densos F16 são convertidos para F32 no host antes do upload; saídas
  densas são convertidas de volta quando necessário.

## Por que o `ggml-vulkan` do llama.cpp tem tantos shaders

Contagem observada em
`vendor/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/`:

- **218 arquivos**: 176 `.comp`, 40 `.glsl`, 1 `.cpp` e 1 `CMakeLists.txt`.
- `.glsl` são, em grande parte, bibliotecas de funções incluídas pelos `.comp`
  (`dequant_funcs.glsl`, `mul_mm_funcs.glsl`, `types.glsl` etc.), não shaders
  completos.
- Os `.comp` são fontes/templates processados por `vulkan-shaders-gen.cpp`
  (78 KB), que compila variantes com `#define` e embute o SPIR-V no binário.

Os principais multiplicadores são:

1. **Escopo de operações muito maior.** O ggml cobre praticamente todo o grafo
   de operações: flash attention completa (prefill/decode, fases, máscaras),
   MoE, SSM/SSM scan, conv1d/2d/3d, pooling, im2col, top-k/argsort, softmax,
   cross-entropy, otimizadores, operações de treino, etc. O Lobster está focado
   no subconjunto de inferência Llama/Qwen em construção.

2. **Dezenas de formatos de quantização.** O llama.cpp suporta Q1_0…Q8_0,
   K-quants, IQ1/IQ2/IQ3/IQ4, TQ, MXFP4, NVFP4, BF16/F16/F32 etc. Muitos
   formatos têm shaders próprios de produto, dequantização, quantização e cópia
   (`mul_mat_vec_q4_k.comp`, `mul_mat_vec_q6_k.comp`, `dequant_q4_k.comp`,
   `mul_mat_vec_iq4_xs.comp`...). Só na família Q4 existem Q4_0, Q4_1, Q4_K,
   Q4_NL, IQ4_NL e IQ4_XS, além de variantes de embedding/cópia.

3. **Especialização em tempo de compilação.** O gerador combina dimensões como:
   - tipo de dados e layout dos blocos;
   - acumulação F32 ou F16 (`f16acc`);
   - caminho escalar, `fp16`, `coopmat` (cm1), `coopmat2` (cm2) e `dot2`;
   - destino F32/F16/BF16 (incluindo BF16 nativo);
   - algoritmo: `mul_mm` vs `mul_mat_vec`, `split_k`, `stream_k`, MoE,
     alinhamentos `nc`/`p021`, fases de decode/prefill do flash attention;
   - `mul_mat_id` com ou sem subgrupos.

   Um único template como `mul_mm.comp` gera muitas variantes de pipeline.
   Isso permite laços desenrolados, constantes de bloco, cargas vetorizadas
   (`vec4`, `f16vec8`, `mat2x4`) e uso direto de matrizes cooperativas.

4. **GLSL sem tipos/estruturas dinâmicas.** Cada formato de bloco tem um
   `struct block_q*` e um decodificador diferente; em geral isso vira código
   especializado por formato em vez de um `if` em runtime.

5. **Diversidade de GPUs e drivers.** As variantes permitem escolher em runtime
   o pipeline adequado ao dispositivo (Vulkan 1.1/1.3, extensões de
   cooperativas, suporte a FP16/BF16, etc.).

## Implicações para o Lobster

- **Não copiar o modelo do llama.cpp**: nosso escopo inicial é inferência com
  quatro formatos e 11 shaders, mantendo o motor Rust puro e mensurável.
- Nosso shader quantizado genérico tem um ramo por bloco/elemento e decodifica
  em F32 escalar; é simples e testável, mas **não é otimizado** frente aos
  kernels especializados do llama.cpp. Não afirmar desempenho sem benchmark.
- Quando os benchmarks mostrarem gargalo, candidatos naturais são:
  - especialização por formato (ex.: variante dedicada Q4_K/Q6_K com laços
    desenrolados e vetorização);
  - geração de variantes no `build.rs` para Vulkan (via `naga`) e/ou WGSL
    separado para WGPU;
  - uso de subgrupos/`coopmat` apenas após dispatch em runtime e validação em
    hardware limitado.
- O catálogo de shaders deve crescer guiado por necessidade medida e cobertura
  de operações, não por paridade superficial com outro projeto.

## Como reproduzir a contagem do ggml

```powershell
$d = 'vendor/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders'
(Get-ChildItem $d -File | Group-Object Extension | Select-Object Name, Count)
```

## Estado e limitações

- Backend Vulkan: 13 shaders WGSL → SPIR-V 1.0 no build via `naga`; testes de
  integração cobrindo operações densas, quantizadas, atenção, plano residente e
  validação contra o CPU; cache LRU de pesos, pool de temporários/staging,
  upload em pipeline e pré-carga em lote; benchmark
  `examples/bench_product_vulkan.rs`.
- Backend WGPU: implementação independente sobre `wgpu 27` (Vulkan/DX12), com
  cópias WGSL do mesmo catálogo e contrato, adaptando buffers/mapeamento do
  WGPU (padding de 4 bytes, readback `MAP_READ`); cache LRU de pesos e pool de
  temporários; mesmos testes de integração e benchmark
  `examples/bench_product_wgpu.rs`.
- Benchmarks de produto de matrizes (1024×1024, lote 4, cache aquecido, RX
  7600, driver AMD 32.0.32031.5009 / LLPC 26.12.1, i5-13400F, rustc 1.99.1
  release) e de inferência completa TinyLlama (prefill/decode) pelos três
  backends estão registrados em [../FASES.md](../FASES.md). Com o pool e o
  shader vetorizado, o produto aquecido ficou em ~0,10–0,23 ms/operação no
  Vulkan e ~0,26–0,61 ms/operação no WGPU, com 0 buffers alocados por operação.
  Ainda não há comparação com llama.cpp em condições equivalentes; qualquer
  comparação futura deve registrar hardware, driver, formato de modelo, threads,
  contexto e configuração equivalente.
- Medição de inferência (TinyLlama Q4_K_M, prompt 16/gen 8, contexto 128,
  mediana de 3): CPU 4 threads ~75,5/32,7 tok/s, Vulkan ~105,1/80,0 tok/s e
  WGPU ~153,1/66,4 tok/s (prefill/decode, com cache de bind groups e warmup na carga), com o mesmo último token greedy;
  houve variação entre coletas (Vulkan já mediu ~115/102 e ~105/78 conforme a
  carga do ambiente). A carga do Vulkan (~0,90 s) e do WGPU (~0,96 s) inclui o
  upload dos ~0,62 GB de pesos; com o KV cache persistente o cache inteiro não
  é mais copiado a cada forward. O Vulkan supera o CPU em ~3,5x no prefill e
  ~4,9x no decode; o WGPU supera o CPU nos dois (~5,2x no prefill e ~4,0x no
  decode). O runtime faz um forward mínimo na carga do WGPU para acionar
  pipelines/buffers; o custo inicial (~0,5 s) saiu do prefill e entrou em
  `carga_s` (~1,53 s).
- Comparação local com o llama.cpp (`vendor/llama.cpp` commit `0fd7adf`,
  build Vulkan em `target/llama-vulkan`, RX 7600, 4 threads): com 8 passos de
  decode o llama.cpp Vulkan mede ~7–10 tok/s porque compila pipelines de
  shader sob demanda (~0,8–1 s no primeiro passo); com 128/256 passos a média
  sobe para ~72–80 tok/s (estado estacionário acima de ~100 tok/s). O Lobster
  pré-compila SPIR-V no build e agora fica na mesma faixa de estado
  estacionário (~102 tok/s), sem o warmup.
- CPU: em 1 thread o Lobster ficou próximo do llama.cpp (~7,3 contra ~8,1
  tok/s); em 4 threads, depois de caminhos F32 diretos para atenção/SwiGLU/soma/
  RMSNorm, RoPE com trigonometria por par, escrita direta no `mat_vec` paralelo
  F32, arredondamento rápido da quantização Q8_K e `F16::to_f32`/`read_f16`
  inline, o Lobster chegou a ~75/33 tok/s (prefill/decode) contra ~142/41,5
  tok/s do llama.cpp CPU na mesma janela. O llama.cpp ainda usa repack/layouts
  SIMD otimizados para Q4_K/Q6_K e paraleliza mais operações; o Lobster lê o
  layout cru do GGUF. As medições de CPU variam muito com os aplicativos de
  fundo do ambiente.
- Próximos candidatos, somente após novo perfilamento: especialização dos
  shaders quantizados (incluindo Q6_K) por formato, kernels de atenção
  dedicados, redução de barreiras/troca de passes entre despachos e otimização
  do CPU (repack/layouts e mais paralelismo). O plano em fases (TinyLlama →
  Gemma 4 → Qwen4) está em [vulkan-aprimoramento.md](vulkan-aprimoramento.md).
