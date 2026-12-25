# Caminho Q8_0 na CPU

O produto Q8_0 × Q8_0 inteiro é o padrão em `x86_64` com AVX2/FMA. Ele
quantiza a ativação em blocos de 32 valores (`q8_0_quant.rs`, mesma fórmula
de `q8_0::quantize_block`), reutiliza os blocos entre projeções que
compartilham a entrada (Q/K/V e gate/up) e consome os pesos Q8_0 sem expandir
a matriz para F32. Entradas não finitas ou com escala F16 não representável
retornam ao caminho F32.

Variáveis de ambiente:

- `LOBSTER_Q8_0_INTEGER=0`: desliga o caminho inteiro e usa o kernel F32
  anterior (ativações sem quantização, logits exatos em relação ao peso
  decodificado).
- `LOBSTER_Q8_0_REPACK=0`: desliga a cópia repackada 8×8 do Q8_0 e usa o
  produto inteiro por linha; economiza a cópia dos pesos em RAM, mas o
  prefill cai para o caminho token a token.
- `LOBSTER_REPACK_MAX_MB=<MiB>`: orçamento **único** de memória para os
  repacks Q4_K e Q8_0 somados. O padrão é metade da memória física
  disponível; `0` desliga todos os repacks. `LOBSTER_Q8_0_REPACK_MAX_MB` é
  aceito como alias legado. `LOBSTER_REPACK=0` também desliga todos. A
  decisão na carga é tudo-ou-nada: se o total elegível dos dois formatos não
  couber, nenhum peso é repackado e repacks tardios ficam bloqueados. A carga
  registra em `CpuBackend::repack_stats()` (`bytes`, `limit` e `status`;
  `CpuBackend::with_repack_limit` permite fixar o orçamento) e, com
  `LOBSTER_REPACK_LOG=1`, imprime no stderr
  `repack: estado=... bytes_usados=... bytes_elegiveis=... limite=...
  motivo=...`. A biblioteca é silenciosa por padrão.
- `LOBSTER_Q8_0_VNNI=0`: desliga o uso de AVX-VNNI (mantém AVX2/FMA).

## Componentes

- `q8_0_quant.rs`: quantização escalar de referência e AVX2 (blocos idênticos,
  verificado campo a campo em teste unitário).
- `q8_0_kernel.rs`: produto inteiro de uma linha Q8_0 com blocos de ativação
  (AVX2/FMA, `abs`/`sign`/`maddubs`), usado quando não há repack.
- `q8_0_repack.rs`: repack 8×8 (8 escalas F16 + 8 partes de 8 linhas × 4
  colunas por bloco de 32). A preparação percorre os grupos de 8 linhas e é
  paralelizada pelo pool; `preload_linear_weights` prepara os pesos na carga.
- `q8_0_gemm4.rs`: GEMM 8 linhas × 4 tokens. Em AVX-VNNI usa `vpdpbusd`
  (forma VEX) com pesos deslocados por `w ^ 0x80` e correção exata
  `-128 * soma(qs)` em i32; o fallback AVX2/FMA usa `abs`/`sign`/`maddubs`.
- `q8_0_int.rs`: cache de ativação (uma entrada por identidade/forma do
  tensor), cache de pesos repackados com orçamento de memória, produto por
  linha/grupo e despacho do pool (inclusive o grupo Q/K/V e gate/up em um
  único job).
- `memory.rs`: detecção de memória física disponível (`GlobalMemoryStatusEx`
  no Windows, `MemAvailable` no Linux) para dimensionar o orçamento.
- `repack_budget.rs`: orçamento único (limite, uso, bloqueio e relatório da
  carga) compartilhado pelos caches Q4_K e Q8_0.

O produto de 4 tokens é usado no prefill (`mat_mul`) e o de 1 token no decode
(`mat_vec`/`mat_vec_group`); tokens restantes de um lote usam o produto por
linha/grupo. A saída F16 continua suportada via buffer temporário.

## Medições

TinyLlama 1.1B Q8_0, i5-13400F, Windows, 6 threads sem afinidade, prompt 32,
geração 128, contexto 256, `rustc` release. Comparação intercalada com
llama.cpp `0fd7adf` compilado com **AVX-VNNI** (`--repack 1`, KV F32, flash
attention desligada) em 25/12/2026:

| Motor | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| Lobster (padrão) | 290,6 | 19,46 |
| Lobster (`LOBSTER_Q8_0_VNNI=0`) | 186,2 | 19,28 |
| llama.cpp (VNNI) | 128,4 | 20,31 |

Em 4 threads: 245,1 / 20,53 contra 113,3 / 21,06. Com contexto 1024 (prompt
512, geração 64): 297,6 / 20,18 contra 130,2 / 19,68. A máquina apresenta
variação grande entre janelas; consulte [q8-llama-gap.md](q8-llama-gap.md)
para as faixas, a ablação por configuração, o custo de RAM e o diagnóstico
que motivou as mudanças.

## Memória

O repack adiciona uma cópia privada dos pesos Q8_0 elegíveis (mesmo tamanho
do original): ~1,05 GB no TinyLlama Q8_0 (working set 1064 → 2116 MB, memória
privada 14 → 1065 MB). Os pesos originais continuam no mmap do arquivo
(páginas de arquivo recuperáveis pelo sistema). O orçamento automático
(metade da RAM disponível) evita o repack em modelos grandes; no
Android/aarch64 o caminho inteiro/repack não é compilado.

## Paridade numérica

O caminho inteiro difere ~1,4% (L2 relativo) do caminho F32 exato porque
quantiza as ativações, como o llama.cpp. Contra o llama.cpp:
`rel_l2 = 0,0143`, `cosine = 0,99991`, top-1 idêntico; os 8 primeiros tokens
greedy coincidem e a divergência aparece em um empate próximo no passo 9.
Com `LOBSTER_Q8_0_INTEGER=0` os 100 tokens do dump greedy continuam idênticos
ao llama.cpp.

## Reprodução

```powershell
cargo run --release -p lobster-llm-runtime --example compare_q8_0_logits -- caminho.gguf
cargo run --release -p lobster-llm-runtime --example dump_greedy_q8_0 -- caminho.gguf saida.bin
cargo test --release -p lobster-core-cpu --lib medir_repack_8x8 -- --ignored --nocapture
.\target\release\lobster.exe bench caminho.gguf --prompt 32 --gen 128 --context 256 --threads 6
```

O exemplo `bench_cpu` mostra o tempo por operação; `bench_q8_matvec` mede o
produto isolado de uma matriz Q8_0 extraída do GGUF. Os dumps locais e o
auxiliar isolado do llama.cpp ficam em `target/`.
