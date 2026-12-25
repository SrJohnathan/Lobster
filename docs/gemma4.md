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

O prefill Gemma é sequencial por token. O cache mantém também o histórico das
camadas locais e pode consumir memória significativa em contextos longos.
Áudio Gemma 4, modelos MoE e variantes sem PLE ainda não estão implementados.
A aceleração específica de GPU permanece sem validação. A implementação usa o
perfil visual `gemma4v`.

## Desempenho e perfil no CPU

Benchmark intercalado no Gemma 4 E2B Q4_K_M (Windows, i5-13400F, 6 threads,
KV F32, flash attention desligada, `--repack 1` no llama.cpp `0fd7adf`
compilado com AVX-VNNI; 3 rodadas, contexto 1024). O llama-bench usa tokens
sintéticos próprios (seed fixo) e o `lobster bench` usa IDs sintéticos
determinísticos, com os mesmos comprimentos.

| Teste | Lobster antes | Lobster agora | llama.cpp | Razão agora |
| --- | ---: | ---: | ---: | ---: |
| prefill 16 | 10,34 tok/s | **70,56** | 101,52 | 0,70× |
| prefill 64 | 10,04 tok/s | **76,73** | 261,15 | 0,29× |
| prefill 512 | 9,31 tok/s | **75,79** | 428,24 | 0,18× |
| decode 64 (após prompt 16) | 10,42 tok/s | **14,66** | 15,24 | 0,96× |
| decode 64 (após prompt 512) | 7,80 tok/s | **13,97** | 14,23 | 0,98× |

O decode ficou em paridade com o llama.cpp (incluindo contexto 512). O
prefill ficou 6–8× mais rápido que antes, mas ainda atrás do llama.cpp, que
processa o prompt com GEMMs maiores e kernels AVX-VNNI em Q4_K/Q6_K.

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

### Perfil por operação (decode, 6 threads)

Exemplo `bench_gemma4` (perfil opt-in com `LOBSTER_GEMMA4_PROFILE=1` ou
`gemma4_profile_enable`; o `TimingBackend` mede as chamadas ao backend e os
contadores do modelo medem a matemática própria). Valores aproximados por
token em contexto curto (prompt 16, geração 8):

| Categoria | ms/token | Fração |
| --- | ---: | ---: |
| `mat_vec` Q4_K (182 chamadas, inclui o output `token_embd` de 226 MB) | ~50–57 | ~65–70% |
| `mat_vec` Q6_K (24 chamadas) | ~9–11 | ~13–14% |
| `mat_vec` F32 denso `inp_gate` + `proj` (70 chamadas) | ~3,5–5 | ~5–6% |
| `mat_vec` F32 `per_layer_model_proj` (1 chamada, 55 MB) | ~2 | ~3% |
| atenção (backend AVX2/paralela) | ~0,4–0,5 (ctx ~50) | <1% |
| GELU | ~0,3–0,4 | <1% |
| RoPE | ~0,03 | <0,1% |
| RMSNorm | ~0,5–0,6 | <1% |
| resto (argmax sobre 262 mil logits, cópias pequenas) | ~1–2 | ~2–3% |

Em contexto maior (prompt 256, decodificação em ~ctx 260), a atenção sobe para
~2,3 ms/token (~3%) e o restante mantém as mesmas proporções. O output
`token_embd` (226 MB de pesos Q4_K lidos por token) é ~15% do decode sozinho;
os produtos lineares das camadas somam ~80%.

### Onde ainda há espaço

1. **Prefill**: o `mat_mul` denso F32 é token-outer (relê o peso por token,
   ~10% do prefill de 512 tokens); blocagem por linhas com 4 tokens reduziria
   a leitura. Os GEMMs Q4_K/Q6_K ainda não usam AVX-VNNI por padrão (o Q4_K
   usa `maddubs`; o VNNI do Q6_K é opt-in) e têm tiles menores que o
   llama.cpp.
2. **Decode**: o output `token_embd` (226 MB/token) domina a banda; os Q6_K
   (24 chamadas/token) ainda usam kernel AVX2 sem VNNI por padrão.

Reprodução:

```sh
cargo run --release -p lobster-llm-runtime --example bench_gemma4 -- E:\gemma-4-E2B-it-Q4_K_M.gguf 16 8 64 6 3
```
