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
$prompt = "<|turn>user`n<image>What color is the image?<turn|>`n<|turn>model`n"
cargo run --release -p lobster-cli -- generate E:\gemma-4-E2B-it-Q4_K_M.gguf --prompt $prompt --mmproj E:\mmproj-F16-gemma.gguf --image foto.png --temp 0 --max 16 --context 512 --threads 4
```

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

O prefill Gemma usa `forward_batch` em chunks de até 64 tokens (GEMMs em lote);
o decode é incremental, um token por vez. O cache mantém também o histórico
das camadas locais e pode consumir memória significativa em contextos longos.
Áudio Gemma 4, modelos MoE e variantes sem PLE ainda não estão implementados.
A aceleração específica de GPU permanece sem validação. A implementação usa o
perfil visual `gemma4v`.

## Desempenho e perfil no CPU

Benchmark no Gemma 4 E2B Q4_K_M (Windows, i5-13400F, 6 threads, afinidade
`0x555`, prioridade alta, KV F32; 3 rodadas, contexto 1024, carga de fundo
~32%). O llama.cpp (`0fd7adf`, AVX-VNNI, `--repack 1`, `-fa off`,
`-ctk f32 -ctv f32`, `-ngl 0`) foi medido na mesma janela com `llama-bench`;
o Lobster foi medido com `bench_gemma4` (3 rodadas por caso). As ferramentas
usam tokens sintéticos diferentes (o llama-bench tem seed própria), então a
comparação é aproximada.

| Teste | Lobster antes (repack Q4_K) | Lobster agora | llama.cpp (mesma janela) | Razão agora |
| --- | ---: | ---: | ---: | ---: |
| prefill 16 | 70,56 tok/s | **99,25** | 172,99 | 0,57× |
| prefill 64 | 76,73 tok/s | **124,37** | 413,33 | 0,30× |
| prefill 512 | 75,79 tok/s | **120,94** | 565,08 | 0,21× |
| decode 64 (após prompt 16) | 14,66 tok/s | **16,65** | 16,61 | 1,00× |
| decode 64 (após prompt 512) | 13,97 tok/s | **15,71** | 16,02 | 0,98× |

O decode ficou em paridade com o llama.cpp (incluindo contexto 512) e o
prefill ficou ~1,4–1,6× mais rápido que antes (99/124/121 contra 71/77/76
tok/s), mas ainda atrás do llama.cpp, que usa GEMMs maiores (mais tokens por
tile) e aproveita melhor o lote. Números absolutos de llama.cpp variam entre
janelas (a coleta anterior tinha 101,52/261,15/428,24 tok/s de prefill e
15,24/14,23 de decode); compare apenas medições da mesma janela.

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

1. **Prefill em lote**: `Gemma4Model::forward_batch` processa chunks de até 64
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

### Perfil por operação (decode, 6 threads)

Exemplo `bench_gemma4` (perfil opt-in com `LOBSTER_GEMMA4_PROFILE=1` ou
`gemma4_profile_enable`; o `TimingBackend` mede as chamadas ao backend e os
contadores do modelo medem a matemática própria). Valores aproximados por
token em contexto curto (prompt 16, geração 64, 6 threads):

| Categoria | ms/token | Fração |
| --- | ---: | ---: |
| `mat_vec` Q4_K (182 chamadas, inclui o output `token_embd` de 226 MB) | ~43 | ~70% |
| `mat_vec` Q6_K (24 chamadas) | ~8 | ~13% |
| `mat_vec` F32 denso `inp_gate` + `proj` (70 chamadas) | ~4 | ~6% |
| `mat_vec` F32 `per_layer_model_proj` (1 chamada, 55 MB) | ~1,8 | ~3% |
| atenção (backend AVX2/paralela) | ~0,5 (ctx ~50) | <1% |
| GELU | ~0,25 | <1% |
| RoPE | ~0,02 | <0,1% |
| RMSNorm | ~0,5 | <1% |
| resto (argmax sobre 262 mil logits, softcap, cópias pequenas) | ~2–3 | ~4% |

Em contexto maior (prompt 256, decodificação em ~ctx 260), a atenção sobe para
~2,3 ms/token (~3%) e o restante mantém as mesmas proporções. O output
`token_embd` (226 MB de pesos Q4_K lidos por token) é ~15% do decode sozinho;
os produtos lineares das camadas somam ~80%.

### Onde ainda há espaço

1. **Prefill**: o `mat_mul` denso F32 é token-outer (relê o peso por token,
   ~15% do prefill de 512 tokens); blocagem por linhas com 4 tokens reduziria
   a leitura. Q4_K/Q6_K já usam VNNI e repack 8×8, mas os tiles de 4 tokens
   ainda são menores que os do llama.cpp; o prefill segue ~2–5× atrás dele.
2. **Decode**: o output `token_embd` (226 MB/token) domina a banda; os Q6_K
   (24 chamadas/token) usam o kernel bruto AVX2 (o VNNI opt-in do Q6_K bruto
   perdeu no microbenchmark) e o Q4_K ainda carrega um overhead de layout por
   grupo de 8 linhas nos kernels de um token.

Reprodução:

```sh
cargo run --release -p lobster-llm-runtime --example bench_gemma4 -- E:\gemma-4-E2B-it-Q4_K_M.gguf 16 8 64 6 3
```
