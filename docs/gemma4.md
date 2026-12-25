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

| Teste | Lobster (tok/s) | llama.cpp (tok/s) | Razão |
| --- | ---: | ---: | ---: |
| prefill 16 | 10,34 | 106,44 | 0,10× |
| prefill 64 | 10,04 | 275,44 | 0,036× |
| prefill 512 | 9,31 | 422,04 | 0,022× |
| decode 64 (após prompt 16) | 10,42 | 15,67 | 0,66× |
| decode 64 (após prompt 512) | 7,80 | 15,77 | 0,49× |

O prefill do Gemma 4 no Lobster é sequencial por token (cada token passa pelo
mesmo forward do decode), então o custo por token é o mesmo do decode e o
llama.cpp, que processa o prompt em lote, fica ~10–45× à frente. A carga com
preload na carga (repack Q4_K paralelo, 1,06 GB) leva ~0,47 s; o primeiro
prompt de 16 tokens ficou em ~1,3 s contra ~2,05 s quando o repack acontecia
durante o prompt.

### Perfil por operação (decode, 6 threads)

Exemplo `bench_gemma4` (perfil opt-in com `LOBSTER_GEMMA4_PROFILE=1` ou
`gemma4_profile_enable`; o `TimingBackend` mede as chamadas ao backend e os
contadores do modelo medem a matemática própria). Valores por token em
contexto curto (prompt 16, geração 8):

| Categoria | ms/token | Fração |
| --- | ---: | ---: |
| `mat_vec` Q4_K (repack 8×8, 182 chamadas) | ~45 | ~49% |
| `mat_vec` F32 `inp_gate` + `proj` (70 chamadas) | ~25 | ~27% |
| `mat_vec` Q6_K (24 chamadas) | ~9 | ~10% |
| `mat_vec` F32 `per_layer_model_proj` (1 chamada, 55 MB) | ~4,4 | ~5% |
| GELU (gate/up e PLE) | ~3,0 | ~3% |
| atenção causal escalar | ~1,5 (ctx ~50) | ~2% |
| RoPE escalar | ~1,3 | ~1% |
| RMSNorm escalar | ~0,5 | <1% |
| resto (alocações, cópias, cache, argmax) | ~6–11 | ~7–12% |

Em contexto maior (prompt 256, decodificação em ~ctx 260), a atenção cresce
linearmente e passa a ~18 ms/token (~16%), enquanto os produtos lineares ficam
em ~74 ms/token (~69%).

Onde está o tempo e o que atacar, em ordem de impacto:

1. **Sem prefill em lote**: o Gemma 4 não tem `forward_batch`/GEMM; implementar
   prefill em lote (como no Llama) é o maior ganho para prompts longos.
2. **`inp_gate` e `proj` são F32 densos com `mat_vec` escalar e serial**
   (393 mil operações por chamada, abaixo do limiar de paralelismo de 3M):
   ~27% do decode. Vetorizar o `mat_vec` denso F32 e/ou paralelizar e/ou
   reduzir a precisão desses pesos corta boa parte desse tempo.
3. **Atenção escalar e single-thread**: ~18 ms/token em ctx 260 e ~36 ms em
   ctx 512; vetorizar (AVX2) e distribuir cabeças no pool, como no Llama.
4. **GELU (`tanh` por elemento) e RoPE (`powf` por cabeça/par)**: ~4,3 ms/token;
   pré-computar frequências do RoPE e vetorizar GELU.
5. **Alocações e cópias por chamada linear** (`Tensor::from_f32` + `zeros` +
   `to_f32` em ~277 chamadas/token) e clones do PLE/cache: ~6–11 ms/token.

Reprodução:

```sh
cargo run --release -p lobster-llm-runtime --example bench_gemma4 -- E:\gemma-4-E2B-it-Q4_K_M.gguf 16 8 64 6 3
```
