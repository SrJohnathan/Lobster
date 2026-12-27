# Por que o llama.cpp gerava mais tokens em Q8_0 (e o que foi feito)

Este documento registra o diagnóstico aberto em 25/12/2026, as correções
aplicadas no backend CPU, a verificação de honestidade da comparação com o
llama.cpp e o custo de memória do repack.

## Evidência inicial

TinyLlama Q8_0, i5-13400F, Windows, 6 threads sem afinidade, prompt 32,
geração 128, CPU. Cinco rodadas intercaladas. Lobster com divisão dinâmica
e spin zero. O llama-bench usa tokens sintéticos e profundidade 32,
KV F32 e flash attention desligado.

| Caminho | Mediana tok/s |
| --- | ---: |
| Lobster F32 anterior | 10,32 |
| Lobster inteiro experimental | 11,32 |
| Lobster inteiro com repack | 12,66 |
| llama.cpp | 21,21 |

A matriz `output.weight` (32000 × 2048, Q8_0, 69.632.000 bytes) isolada:

| Threads | GGML | Lobster F32 | Lobster inteiro | Lobster repack |
| --- | ---: | ---: | ---: | ---: |
| 1 | 9,864 ms | 16,595 ms | 14,991 ms | 6,868 ms |
| 4 | 2,210 ms | 4,590 ms | 3,947 ms | 3,325 ms |
| 6 | 2,273 ms | 4,034 ms | 3,580 ms | 3,403 ms |

Leitura importante: com 1 thread o kernel repack já era 1,44× mais rápido
que o GGML, mas escalava mal em 4–6 threads. O problema não estava apenas
no produto inteiro, e sim no custo por operação, no kernel de atenção, no
prefill e na configuração do pool.

## Diagnóstico por operação

O exemplo `bench_cpu` (backend de medição por operação) mostrou, no decode
de 128 tokens com 22 camadas:

- `mat_vec`/`mat_vec_group`: ~87% do tempo, a ~20 GB/s (limite de banda do
  kernel isolado em streaming é ~25–27 GB/s);
- `attention`: ~11% (~6 ms/token), implementação escalar com `exp` por
  elemento;
- `swiglu`/`rope`/`rms_norm`/`add`: ~1%.

No prefill de 32 tokens, `mat_mul` era 93% do tempo, usando produto inteiro
token a token (sem bloqueio de 4 tokens) e com `exp` escalar na atenção e no
SwiGLU. O repack 8×8 era preparado na primeira utilização (durante o prefill)
e a quantização das ativações era escalar.

## Correções aplicadas

1. **Atenção e SwiGLU em AVX2/FMA** (`simd_avx2/attention*.rs`, `math.rs`):
   produto escalar com dois acumuladores, softmax com `exp` polinomial
   vetorizado (erro relativo máximo ~2,5e-7) e soma de `values` em blocos de
   32 dimensões. A atenção caiu de ~314 µs para ~40 µs por chamada (7,8×) e o
   `attention_batch` do prefill de ~1,4 ms para ~65–90 µs. Em contextos
   longos a atenção é distribuída por cabeças no pool (limiar de 100 mil
   produtos).
2. **Repack Q8_0 8×8 paralelo e GEMM de 4 tokens** (`q8_0_repack.rs`,
   `q8_0_gemm4.rs`): a cópia repackada é preparada em paralelo na carga
   (`preload_linear_weights`), saindo do primeiro prefill. O GEMM processa
   8 linhas × 4 tokens por bloco usando `vpdpbusd` (AVX-VNNI, forma VEX via
   asm) com correção exata `-128 * soma(qs)`, e tem fallback AVX2/FMA com
   `abs`/`sign`/`maddubs`. O decode usa o mesmo produto inteiro por grupo de
   8 linhas (VNNI quando disponível, com fallback AVX2).
3. **Quantização das ativações em AVX2** (`q8_0_quant.rs`): mesma fórmula do
   caminho escalar (`d = max/127`, arredondamento meio-para-longe-do-zero,
   escala F16), produzindo blocos idênticos aos escalares (teste de igualdade
   campo a campo).
4. **Caminho inteiro como padrão**: em `x86_64` com AVX2/FMA o produto Q8_0
   usa ativações quantizadas em Q8_0 (como o llama.cpp) e o repack 8×8 fica
   ativo quando há F16C e o orçamento de memória permite. Opt-outs:
   `LOBSTER_Q8_0_INTEGER=0`, `LOBSTER_Q8_0_REPACK=0`, `LOBSTER_Q8_0_VNNI=0`.
5. **Pool**: escalonamento guiado (chunks grandes no início, pequenos no fim),
   spin adaptativo (2 ms só quando `threads * 4 <=` processadores lógicos;
   `LOBSTER_POOL_SPIN_US` sobrepõe), 128 chunks por thread e teto de 512 grupos
   (`LOBSTER_POOL_CHUNKS`/`LOBSTER_POOL_CHUNK`).

## Honestidade da comparação: build do llama.cpp

A primeira rodada de benchmarks usou o binário de referência em
`target/gemma4-reference` compilado com `GGML_AVX_VNNI=OFF`; o `system_info`
não listava VNNI, enquanto o Lobster usava AVX-VNNI no GEMM de prefill.
O build foi reconfigurado com `-DGGML_AVX_VNNI=ON` e reconstruído (agora
`system_info` mostra `AVX_VNNI = 1`), e as medições foram refeitas. O
llama.cpp ganhou ~12% no prefill (114,8 → 128,4 tok/s); o Lobster manteve
~2,2–2,3× de vantagem no prefill. Também foi medido o Lobster forçado em
AVX2 (`LOBSTER_Q8_0_VNNI=0`): 186,2 tok/s de prefill, ainda ~1,45× acima do
llama.cpp com VNNI, mostrando que o bloqueio de 4 tokens sobre o repack 8×8
é o fator principal do prefill, não apenas o VNNI.

## Resultado depois das correções (llama.cpp com AVX-VNNI)

Benchmarks intercalados, mesma janela e mesmos parâmetros; cada rodada inicia
processos novos. A máquina varia bastante entre janelas, então a razão na
mesma rodada é mais informativa que o valor absoluto.

### 6 threads, prompt 32, geração 128, contexto 256 (5 rodadas)

| Motor | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| Lobster (padrão, VNNI) | **290,6** (273,1–303,0) | 19,46 (19,04–20,87) |
| Lobster (`LOBSTER_Q8_0_VNNI=0`) | 186,2 (174,3–202,1) | 19,28 (18,22–22,03) |
| llama.cpp `--repack 1` (VNNI) | 128,4 (126,0–134,1) | 20,31 (18,43–23,16) |

### 4 threads, prompt 32, geração 128 (3 rodadas)

| Motor | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| Lobster (padrão) | **245,1** (222,6–257,8) | 20,53 (19,65–20,55) |
| llama.cpp (VNNI) | 113,3 (108,2–116,9) | 21,06 (20,99–21,31) |

### 6 threads, prompt 512, geração 64, contexto 1024 (3 rodadas)

| Motor | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| Lobster (padrão) | **297,6** (291,1–310,5) | 20,18 (19,54–21,71) |
| llama.cpp (VNNI) | 130,2 (123,3–131,8) | 19,68 (18,60–20,23) |

Resumo honesto: o prefill é ~2,2–2,3× mais rápido que o llama.cpp com o
mesmo ISA; o decode fica dentro da variação da máquina (llama.cpp ~4% à
frente em contexto curto; Lobster ~2,5% à frente em contexto 1024).

### Ablação (6 threads, prompt 32, geração 128, 3 rodadas, janela anterior)

| Configuração | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| `LOBSTER_Q8_0_INTEGER=0` (F32 legado) | 40,8 | 20,08 |
| Inteiro sem repack (`REPACK=0`) | 46,4 | 19,57 |
| Padrão (inteiro + repack + VNNI) | **275,2** | 20,07 |

## Memória do repack

Medição no TinyLlama Q8_0 (32 tokens de prefill, 6 threads):

| Configuração | Working set pico | Memória privada pico |
| --- | ---: | ---: |
| `LOBSTER_Q8_0_REPACK=0` | 1064 MB | 14 MB |
| Padrão (repack ativo) | 2116 MB | 1065 MB |

Os pesos originais ficam no mmap do GGUF (páginas de arquivo limpas, que o
sistema pode recuperar sob pressão). A cópia repackada é memória privada
comprometida, do mesmo tamanho dos pesos elegíveis (~1,1 GB no TinyLlama
Q8_0; ~477 MB no TinyLlama Q4_K_M; ~1,1 GB no Gemma 4 E2B Q4_K_M; ~7 GB num
7B Q8_0; dezenas de GB num 35B). Para modelos grandes isso não é aceitável
por padrão, então **Q4_K e Q8_0 compartilham um único orçamento**:

- padrão: metade da memória física disponível (`GlobalMemoryStatusEx` no
  Windows, `MemAvailable` do `/proc/meminfo` no Linux; 4 GiB se não for
  possível detectar);
- `LOBSTER_REPACK_MAX_MB=<MiB>` sobrescreve o orçamento (`0` desliga os
  repacks sem desligar o caminho inteiro); `LOBSTER_Q8_0_REPACK_MAX_MB` é
  aceito como alias legado. `LOBSTER_REPACK=0` desliga todos os repacks e
  `LOBSTER_Q8_0_REPACK=0` desliga apenas o Q8_0;
- a decisão na carga é tudo-ou-nada sobre o total elegível dos dois formatos:
  se não couber, nenhum peso é repackado (e o backend bloqueia repacks
  posteriores), evitando encher a RAM pela metade. O prefill cai para o
  caminho por linha (~45–50 tok/s no TinyLlama Q8_0; ~96 tok/s no Q4_K_M),
  mas não há cópia extra;
- no Android/aarch64 o módulo `q8_0_int` (inteiro + repack) nem é compilado
  hoje: o caminho é exclusivo de `x86_64`, então o repack não pesa no Android.

A carga registra a decisão em [`RepackStats`] (`bytes`, `limit`, `status`) e,
quando o usuário pede com `LOBSTER_REPACK_LOG=1`, imprime uma linha no stderr
(a biblioteca é silenciosa por padrão):

```
repack: estado=ligado bytes_usados=1099071488 bytes_elegiveis=1099071488 limite=20479166464 motivo=todos_os_pesos_elegiveis
```

Estados/motivos: `ligado`/`todos_os_pesos_elegiveis`, `desligado` com
`desligado_por_configuracao` (limite zero ou `LOBSTER_REPACK=0`),
`orcamento_insuficiente` ou `sem_pesos_elegiveis`. Exemplos medidos no
TinyLlama Q8_0: padrão 1.099 GB usados/limite ~20 GB; `LOBSTER_REPACK=0`
(0 bytes, motivo desligado_por_configuracao); `LOBSTER_REPACK_MAX_MB=100`
(0 bytes, elegíveis 1.099 GB, limite 100 MiB, motivo orcamento_insuficiente).

Ideias para eliminar a cópia extra no futuro (não implementadas): trocar o
armazenamento do tensor pelo layout repackado na carga (uma cópia só, sem
mmap para esses tensores) exige um marcador de layout no tensor e cuidado
com fallback/GPU; no Linux, `madvise(MADV_DONTNEED)` nas faixas repackadas
liberaria as páginas de arquivo, mas o Windows não tem equivalente direto e
as páginas já são recuperáveis pelo sistema.

## Preload do Gemma 4 na carga

O caminho do Gemma 4 não chamava `preload_linear_weights`; o repack Q4_K
acontecia sob demanda durante o primeiro prompt. Agora `Gemma4Model::preload_weights`
pré-carrega os tensores lineares (embedding/output, `per_layer_model_proj`,
`attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`,
`inp_gate`, `proj`) e o runtime o chama em `Model::preload`.

Medição intercalada no Gemma 4 E2B Q4_K_M (6 threads, KV F32, 5 rodadas,
binário anterior x atual; o log mostra `repack: estado=ligado
bytes_usados=1113882624 limite=~20 GB motivo=todos_os_pesos_elegiveis`):

| Primeiro prompt | Antes (repack no prompt) | Depois (repack na carga) |
| --- | ---: | ---: |
| prompt 16, gen 8 | carga 0,150 s / prefill 2,054 s (7,79 tok/s) | carga 0,845 s / prefill 1,318 s (**12,14 tok/s**) |
| prompt 64, gen 8 | carga 0,152 s / prefill 6,066 s (10,55 tok/s) | carga 0,848 s / prefill 5,295 s (**12,09 tok/s**) |

O primeiro prompt ficou ~1,56× mais rápido (16 tokens) e ~1,15× mais rápido
(64 tokens); o custo de repack saiu do prompt e foi para a carga. O repack
Q4_K agora também é paralelizado pelo pool (grupos de 8 linhas, acima de
256 KiB): a carga do Gemma 4 caiu de ~0,85 s para ~0,47 s (1,11 GB) e a do
TinyLlama Q4_K_M de 0,269 s para 0,149 s (477 MB, medianas intercaladas de
5 rodadas), sem mudar o prefill. O tempo total até o primeiro token de 16
tokens ficou em ~1,8 s contra ~2,2 s do caminho antigo.

## Paridade numérica e tolerância

- O caminho inteiro quantiza as ativações em Q8_0, como o llama.cpp, e por
  isso os logits diferem ~1,4% (L2 relativo) do caminho F32 exato. Contra o
  llama.cpp: `rel_l2 = 0,0143`, `cosine = 0,99991`, top-1 idêntico; os 8
  primeiros tokens greedy coincidem e a divergência ocorre em um empate
  próximo no passo 9 (logits 10,48 vs 10,55). Com `LOBSTER_Q8_0_INTEGER=0`
  os 100 tokens do dump greedy continuam idênticos ao llama.cpp.
- O teste `llamacpp_parity` (TinyLlama Q4_K_M) foi investigado depois do
  ajuste de tolerância. A referência antiga tinha sido gerada com os padrões
  do llama.cpp (flash attention ligada e KV efetivo diferente do Lobster).
  Medições com o mesmo build e variantes legítimas do próprio llama.cpp:

  | Comparação | rel_l2 | cosine |
  | --- | ---: | ---: |
  | llama.cpp FA on × FA off (KV F32) | 0,0195 | 0,99981 |
  | llama.cpp KV F32 × F16 (FA off) | 0,0209 | 0,99979 |
  | Lobster × llama.cpp (KV F32, FA off) | 0,0206 | 0,99979 |

  Ou seja, o próprio llama.cpp varia ~2% em L2 relativo entre configurações
  legítimas neste modelo (sensibilidade numérica das 22 camadas), e o limite
  original de 0,02 era menor que esse ruído. A referência canônica em
  `target/llamacpp-ref` foi regerada com `-ctk f32 -ctv f32 -fa off -t 1` e
  o teste agora usa `rel_l2 < 0,03`, `cosine > 0,9995` e top-1 idêntico, com
  essa justificativa registrada no código. A precisão dos kernels continua
  verificada por testes unitários contra as referências escalares
  (tolerâncias 1e-4 a 2e-5), que são o guarda de regressão real; o teste de
  ponta a ponta é um teste de fumaça e de top-1.

## Reprodução no Windows

```powershell
cargo build --release -p lobster-cli
cargo build --release -p lobster-llm-runtime --example bench_cpu
cargo build --release -p lobster-core-cpu --example bench_q8_matvec
# llama.cpp de referência com AVX-VNNI (gera llama-bench e llama-debug):
cmake -S vendor/llama.cpp -B target/gemma4-reference -DGGML_AVX_VNNI=ON -DLLAMA_BUILD_EXAMPLES=ON
cmake --build target/gemma4-reference --config Release --target llama-bench llama-debug
.\target\gemma4-reference\bin\Release\llama-debug.exe -m vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf `
  -p "The capital of France is" --save-logits --logits-output-dir target/llamacpp-ref `
  -ngl 0 -ctk f32 -ctv f32 -fa off -t 1
.\scripts\bench-q8-engines.ps1 -Model caminho.gguf -Lobster .\target\release\lobster.exe -LlamaBench .\target\gemma4-reference\bin\Release\llama-bench.exe -Rounds 5 -Generation 128
.\target\release\lobster.exe bench caminho.gguf --prompt 32 --gen 128 --context 256 --threads 6
.\target\release\examples\bench_cpu.exe caminho.gguf 32 128 256 6 3
python scripts/bench-q8-ggml-reference.py --model caminho.gguf --threads 6 --rounds 7 --repeats 30
```

O perfil do pool é opcional (`LOBSTER_POOL_PROFILE=1`). As DLLs do llama.cpp
usadas nos scripts externos não são dependências do motor Lobster.
