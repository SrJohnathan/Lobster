# Roadmap de Desempenho CPU — Lobster vs llama.cpp

Este documento registra o diagnóstico verificado em `crates/lobster-core-cpu`, as otimizações já aplicadas e a fila priorizada de trabalho para alcançar e superar o `llama.cpp` em inferência CPU.

## 1. Cenário de referência

- **Modelo:** `vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`
  - **Q4_K linear:** 134 tensores, `477.167.616` bytes (`455,1 MiB`, `75,8%` dos bytes lineares).
  - **Q6_K linear:** 21 tensores, `152.678.400` bytes (`145,6 MiB`, `24,2%` dos bytes lineares):
    - 10× `ffn_down.weight` (`[5632, 2048]`): `90,2 MiB` (`62,0%` do Q6_K)
    - `output.weight` (`[2048, 32000]`): `51,3 MiB` (`35,2%` do Q6_K)
    - 10× `attn_v.weight` (`[2048, 256]`): `4,1 MiB` (`2,8%` do Q6_K — mas 10 das 21 chamadas)
  - **Total de pesos lineares lidos por token no decode:** `629.846.016` bytes (`600,7 MiB`).
- **Hardware medido:** Intel Core i5-13400F (híbrido P-cores/E-cores; suporta `avx2`, `fma`, `f16c`, `avxvnni`).
- **Configuração de referência:** 4 threads, `prompt=16`, `gen_tokens=8`, `context=64`, mediana de 7 execuções (com 1 aquecimento fora da conta).
- **Saída verificada:** `ultimo_token=29958`.

### Comparação inicial (CPU em 31–39%, antes das mudanças F16C)

| Ferramenta | Prefill (`prompt=16`) | Decode (`gen=8`) | Banda efetiva (decode) |
|---|---:|---:|---:|
| Lobster | `139,5 tok/s` (`114,7 ms`) | `30,2 tok/s` (`264,8 ms`, `33,1 ms/tok`) | `~19,0 GB/s` (Q4_K `~19,5 GB/s`, Q6_K `~21,1 GB/s`) |
| llama.cpp `0fd7adf` (`-t 4 -ngl 0`) | `206,6 ± 13,7 tok/s` (`77,4 ms`) | `34,7 ± 0,8 tok/s` (`28,8 ms/tok`) | `~21,9 GB/s` |

> **Nota:** `target/llama-build/CMakeCache.txt` registra `GGML_NATIVE=OFF`. Sempre confirmar as flags de compilação do `llama.cpp` usado na comparação.

### Gargalos principais identificados

- **Decode (`~4,3 ms/tok` de gap, ~13%):** fortemente limitado por banda de RAM (`~630 MB`/token) e latência fixa de sincronização entre os 155 produtos lineares por token. Atenção (`~3,6%`, `~1,2 ms/tok`) não explica sozinha a distância.
- **Prefill (`~37,3 ms` de gap, ~32%):** limitado por compute, spills de registradores, cópias/transposições intermediárias e bloqueio de apenas 4 tokens por passada no peso.

## 2. Já concluído

### Otimização do kernel Q4_K 8×8 (F16C em runtime + zero `call` + streaming)

Arquivos alterados em `crates/lobster-core-cpu`:

- `src/simd_avx2/mod.rs`: detecção em runtime `f16c_available()` (`avx2 && fma && f16c`).
- `src/simd_avx2/q4_k_8x8_common.rs`:
  - `load_block_scales_f16c` com `_mm_shuffle_epi8` + `_mm256_cvtph_ps` (sem laço escalar nem branches).
  - Fallback `load_block_scales_scalar` sem bounds checks para CPUs sem F16C.
  - `unpack_mins_scales`, `decode_scales`, `broadcast_q8_i32` e `interleave_rhs` com leitura via ponteiro validado e `blend`/`shuffle` antes da máscara de nibbles.
- `src/simd_avx2/q4_k_8x8.rs` e `src/simd_avx2/q4_k_8x8_gemm.rs`:
  - Corpo do laço expandido via `macro_rules!` dentro de cada função `#[target_feature]` (evita `call` por bloco; `rustc` não permite `#[inline(always)]` com `#[target_feature]`).
  - Streaming por chunk `c in 0..4` com `vpbroadcastd`.
- `src/ops_quant.rs`: `mat_vec_repacked_parallel` escreve direto em `output.as_f32_mut()` quando a saída é F32 (sem alocar `temp` nem copiar).
- `src/simd_avx2/q4_k_8x8_tests.rs`: teste de paridade `f16c_e_scalar_concordam_no_gemv_e_no_gemm4` cobrindo bordas F16 (zero e subnormal).

**Resultado no assembly release (`rustc --emit=asm`):**

- `q4_k_8x8` (GEMV/decode): `hot_calls` `1 → 0`, `bounds_calls` `1+2 → 0`, `vcvtph2ps` `0 → 2`, `ymm_stack_ops` `22 → 15`.
- `q4_k_8x8_gemm4` (prefill): `hot_calls` `3 → 0`, `bounds_calls` `7+2 → 0`, `vcvtph2ps` `0 → 2`, `vpshufd` `17 → 8`, `vpblendd` `16 → 2`.

**Resultado relativo (CPU disputada a 46–63%, usando Q6_K como controle interno):**

- Prefill `Q4_K / Q6_K`: `4,83–4,87×` → mediana **`4,12×`** (`~15%` menor no kernel Q4_K relativo).
- Decode `Q4_K / Q6_K`: `3,39–3,49×` → mediana **`3,30×`** (faixa `3,07–3,64×`; medição em janela ociosa pendente).

## 3. Fila priorizada

### Decode (reduzir latência fixa e aproximar da banda máxima da RAM)

> No Gemma 4 E2B o decode atingiu ~93% do pico de banda de memória (~28 GB/s
> de ~30 GB/s medidos com 6 threads) e a otimização foi suspensa; ver a
> decisão e as opções futuras em `docs/gemma4.md` ("Onde ainda há espaço").

1. **Barreira lock-free (spin + atomic) no `SpinPool`** (`src/pool.rs`):
   - Eliminar `Mutex` + `Condvar` do caminho quente de `execute` (hoje há dezenas de travas de mutex por token ao longo dos ~111 despachos paralelos).
   - Manter fallback de espera em `Condvar` após `SPIN_DURATION` com protocolo livre de *lost wakeup* (`SeqCst`).
   - Status: **concluído** (`pool.rs`, `SPIN_DURATION = 100 µs`, validado com teste `acorda_workers_apos_dormirem_e_suporta_muitos_despachos`).
2. **Fusão de Q/K/V e Gate/Up em um único despacho paralelo** + revisão de `PARALLEL_MIN_WORK`:
   - Hoje `attn_q`, `attn_k`, `attn_v` são 3 despachos separados, e `PARALLEL_MIN_WORK = 3_000_000` mantém as 44 matrizes `[2048, 256]` (`14,3 MB`, `~2,3%` dos bytes lineares) em 1 thread no decode.
   - Status: **concluído** (`mat_vec_group` no contrato `Backend` + `projection_group.rs`; o Gemma 4 agrupa `q+k+v` nas camadas com KV próprio e `gate+up` no FFN, ver `docs/gemma4.md`).
3. **Prefetch de software (`_mm_prefetch`) e afinidade / contagem de threads no i5-13400F:**
   - Testar prefetch dos próximos blocos em Q4_K 8×8 e Q6_K; medir 4 vs 6 threads (P-cores vs E-cores).
   - Status: planejado.
4. **Q6_K `vcvtph2ps` (F16C em runtime):**
   - `q6_k_q8_k_avx2` já tem `hot_calls=0` e `bounds=0`, apenas `vcvtph2ps=0` (1 conversão F16 por bloco de 210 bytes — ganho pequeno, implementação barata).
   - Status: planejado.
5. **Atenção e SwiGLU com SIMD/paralelismo** (`src/ops_f32.rs`):
   - Hoje são 100% escalares e single-thread; importante sobretudo para ultrapassar o `llama.cpp` e em contextos maiores que 64.
   - Status: **concluído** (atenção AVX2 com janela e divisão por faixas de posições no decode — `attention.rs`/`attention_split.rs`; GELU/SwiGLU e softcap vetorizados em AVX2; ver `docs/gemma4.md`).

### Prefill (fechar o gap de ~32%)

1. **Eliminar alocação `temp` e `write_transposed` em `mat_mul` F32** (`src/ops_quant_batch.rs`):
   - Escrever direto no layout `[batch, rows]` (para o repack 8×8, cada grupo grava 8 floats contíguos por token em faixas disjuntas).
   - Status: **concluído** (`ops_quant_batch.rs` + `ops_quant_batch_fill.rs`, mantendo `temp` apenas para saída F16).
2. **Reduzir spills no `q4_k_8x8_gemm4` (`ymm_stack_ops=52`) e bloquear 8/16 tokens:**
   - Hoje `fill_group` percorre o peso repackado 4 vezes para `prompt=16`.
   - Status: planejado.
3. **Limpar `q6_k_q8_k_group4_avx2` e `q4_k_q8_k_group4_avx2`:**
   - Assembly atual mostra `bounds=4`, `vcvtph2ps=0` e `ymm_stack_ops=66` (Q6_K) / `80` (Q4_K).
   - Status: planejado.
4. **Perfil `[profile.release]` no `Cargo.toml`:**
   - Medir `lto = "thin"` e `codegen-units = 1` (não presumir ganho sem benchmark).
   - Status: planejado.
5. **Dispatch opcional de AVX-VNNI (`vpdpbusd`) em runtime:**
   - Aproveitar `avxvnni` do i5-13400F no prefill compute-bound, preservando fallback AVX2/FMA e escalar.
   - Status: **concluído** (GEMM Q4_K 8×8 e Q6_K 8×8 com `vpdpbusd` por padrão no prefill, com seleção em runtime e fallback AVX2+FMA; ver `docs/gemma4.md`). O GEMV de um token (decode) permanece AVX2/FMA porque está limitado por banda, não por computação.

### Medição pós-implementação (F16C + `SpinPool` lock-free + `mat_mul` F32 direto)

Execução com carga de CPU em `2%`, clock reportado `2500 MHz` (mesmo patamar de `attention_batch ≈ 14,3 ms` da execução inicial desta sessão; **não** comparável diretamente em `tok/s` absolutos com a janela anterior em clock mais alto / Turbo):

- `ultimo_token=29958` (inalterado).
- **Prefill:** `271,42 ms` (`mat_mul_q4k = 193,70 ms`, `mat_mul_q6k = 47,69 ms`, `attention_batch = 14,31 ms`) — razão **`Q4_K / Q6_K = 4,06×`** (vs `4,83–4,87×` antes; `−16%` relativo). Na execução inicial no mesmo patamar (`attention_batch = 14,53 ms`), prefill total era `332,98 ms`.
- **Decode:** `384,51 ms` (`mat_vec_q4k = 270,27 ms`, `mat_vec_q6k = 87,37 ms`, `attention = 17,26 ms`) — razão **`Q4_K / Q6_K = 3,09×`** (vs `3,39–3,49×` antes; `−9%` a `−11%` relativo). Na execução inicial no mesmo patamar (`attention = 18,02 ms`), decode total era `526,56 ms`.
- *(A comparação lado a lado com `llama.cpp 0fd7adf` na mesma janela/clock ainda está pendente.)*

## 4. Protocolo de medição

- Sempre separar **prefill** e **decode**, registrar **carga da CPU**, **threads**, **contexto**, **mediana e variação** de múltiplas execuções.
- Validar correção numérica (`ultimo_token=29958` no TinyLlama e testes unitários/de paridade; `logits_batem_com_llamacpp` quando a fixture estiver gerada).
- Sob carga externa de CPU, usar a razão `Q4_K / Q6_K` na mesma execução como controle relativo antes de concluir ganho ou regressão.
- Só declarar que alcançamos ou passamos o `llama.cpp` após medição **na mesma janela ociosa** com flags equivalentes.

## 5. Comparação intercalada com llama.cpp

Medição local em 25/12/2026 com o TinyLlama Q4_K_M, i5-13400F, CPU e 4 threads. Foram alternadas a ordem dos motores em 7 rodadas, com aquecimento interno em cada processo. O Lobster foi recompilado em release. O `llama-bench` reportou commit `0fd7adf`, MSVC 19.51, e foi usado o binário existente em `vendor/llama.cpp/build-bench-static/bin`. Seu cache CMake registra `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF` e AVX2 habilitado.

| Motor | Prefill 16 tokens, mediana | Decode 8 passos, mediana |
|---|---:|---:|
| Lobster | 86,99 ms / 183,93 tok/s | 215,87 ms / 37,06 tok/s |
| llama.cpp | 86,86 ms / 184,21 tok/s | 207,38 ms / 38,58 tok/s |

Faixas de tempo mín–máx em ms

- Lobster, prefill 83,07–92,77 e decode 212,65–238,19.
- llama.cpp, prefill 80,87–97,94 e decode 203,64–245,27.

O prefill ficou praticamente empatado nesta amostra. A mediana do decode do Lobster levou 4,1% mais tempo. As faixas se sobrepõem. O Lobster informou `ultimo_token=29958` em todas as rodadas.

Ambos usaram KV F32. O Lobster usou capacidade 64 e o llama-bench usou profundidade 16 no decode, com capacidade de contexto definida pelo próprio benchmark. O Lobster usa tokens determinísticos e geração por argmax com instrumentação por operação. O llama-bench usa tokens sintéticos e mede as fases separadamente. Portanto a comparação é aproximada. Não foi possível coletar clock e carga via CIM neste ambiente, e não foi fixada afinidade. Não há confirmação de clock constante ou de janela ociosa.

Comandos de reprodução, alternando a ordem dos motores entre rodadas

```powershell
cargo build --release -p lobster-llm-runtime --example bench_cpu
$model = 'vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf'
target/release/examples/bench_cpu.exe $model 16 8 64 4 1
$llama = 'vendor/llama.cpp/build-bench-static/bin/llama-bench.exe'
& $llama -m $model -t 4 -ngl 0 -ctk f32 -ctv f32 -fa off -r 1 -o json --offline -p 16 -n 0
& $llama -m $model -t 4 -ngl 0 -ctk f32 -ctv f32 -fa off -r 1 -o json --offline -p 0 -n 8 -d 16
```

Os resultados individuais desta execução estão em `target/cpu-compare-results.json`, com saídas detalhadas em `target/compare-*`. Esses arquivos locais não fazem parte do código versionado.

## 6. Experimento de projeções agrupadas

O decode agrupa Q/K/V e Gate/Up pelo contrato `mat_vec_group`. O CPU usa um despacho do pool para grupos elegíveis Q4_K/Q6_K com saída F32, compartilhando a quantização da entrada. Outros casos usam os produtos individuais. O prefill permanece inalterado.

Comparação com o checkpoint `4925da1`, TinyLlama Q4_K_M, 4 threads, contexto 64, 7 rodadas intercaladas em release. Cada processo executou um aquecimento e uma medição.

| Geração | Decode antes, mediana | Decode agrupado, mediana |
|---|---:|---:|
| 8 passos | 224,33 ms | 225,04 ms |
| 32 passos | 1.594,23 ms | 1.514,22 ms |

A bateria de 32 passos variou bastante entre rodadas, de 1.036,56 a 1.857,64 ms no checkpoint. Na última rodada, os tempos foram 1.066,79 e 1.022,32 ms. Não foi possível controlar clock e afinidade. O ganho de decode ainda precisa ser confirmado em uma janela estável. Os resultados brutos estão em `target/fusion-results.json` e `target/fusion-long-results.json`.

Para repetir a medição do código atual, execute `cargo run --release -p lobster-llm-runtime --example bench_cpu -- vendor/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf 16 32 64 4 7`. Para comparar com o checkpoint, compile a mesma opção no commit anterior e alterne os executáveis.

## 7. Q4_0 e Q8_0 no CPU

Os produtos matriz-vetor e os produtos por token no prefill usam AVX2/FMA quando disponíveis. Os kernels expandem os quants diretamente em registradores e aplicam a escala F16 em F32. O caminho escalar permanece disponível. O decode também pode agrupar projeções Q4_0/Q8_0 com as projeções K elegíveis. A entrada desses dois formatos permanece F32.

Benchmark sintético de `mat_vec`, release, 4 threads, três rodadas intercaladas. Cada valor é a mediana das medianas de nove amostras de cinco produtos. Os pesos são reutilizados e podem permanecer em cache.

| Formato | Matriz | Antes | AVX2/FMA |
|---|---|---:|---:|
| Q4_0 | 2048×2048 | 2,100 ms | 0,366 ms |
| Q4_0 | 5632×2048 | 4,522 ms | 2,457 ms |
| Q8_0 | 2048×2048 | 2,330 ms | 0,670 ms |
| Q8_0 | 5632×2048 | 4,985 ms | 1,197 ms |

Houve variação considerável entre amostras e o clock não foi controlado. Estes resultados medem kernels sintéticos e não estabelecem o ganho de inferência de um modelo Q8_0. Os arquivos locais estão em `target/legacy-before-*.txt` e `target/legacy-after-*.txt`.

Para medir o caminho atual, execute `cargo run --release -p lobster-core-cpu --example bench_legacy_quant`.
