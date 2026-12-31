# AATC: notas para o Lobster

Fonte: Laus, Verdun, Wang, Calmon, Krahmer, *KV Cache Compression Through the Lens of Transform Coding*, arXiv:2608.14191v1 (ago/2026), CC BY 4.0. https://arxiv.org/abs/2608.14191
Código de referência (Python): https://github.com/HannahLaus/aatc-kv-cache-transform-coding
Este texto é um resumo com palavras próprias. O código não foi executado.

## Ideia
Em vez de dar os mesmos bits a todos os canais de K e V, o AATC descorrelaciona os canais e dá mais bits aos que mais afetam a **saída da atenção**.

## Transformada (por camada, para K e para V)
Com `X` = entradas da camada nos dados de calibração e `W` = `W_K` ou `W_V`:

1. `Σ = XᵀX / T` e Cholesky `Σ = L Lᵀ`.
2. SVD reduzida: `Lᵀ W = U S Pᵀ`.
3. `A = L⁻ᵀ U √S` e `B = √S Pᵀ`, de modo que `W = A B`.
4. O cache guarda `H = X A`. A chave ou valor original é `H B`.

Com várias cabeças, o artigo agrupa em G grupos (um `B` por grupo): G=2 no Llama, G=1 no Qwen.

## Alocação de bits
Cada canal `c` de cada camada recebe um peso:

- **Keys:** média, na calibração, de `(B_c · q)²`, somando as cabeças de query que usam a mesma cabeça KV.
- **Values:** norma ao quadrado da linha `c` de `B_V W_O`.

Os bits saem de *reverse water-filling* sobre `peso × variância`, com orçamentos separados para K e V. Canal com pouco peso pode receber 0 bits. No artigo:

- A alocação é global entre camadas, com faixa de 0 a 16 bits por canal.
- Variância e peso de K são normalizados pelo percentil 95 de cada camada.
- As três primeiras camadas são protegidas com mais bits.

## Quantização em uso
- Simétrica e uniforme (sem *zero-point*).
- Escala fixa por canal `s_c`: percentil 99 de `|h_c|` na calibração.
- Escala por token e grupo: `α = máx |h_c / s_c|`.
- Passo: `Δ = 2 α s_c / 2^b_c`.
- Ficam em precisão total os 4 primeiros tokens e uma janela recente de 128, esvaziada de 16 em 16.

## Calibração
- Transformada: wikitext2.
- Alocação: 256 sequências de 2048 tokens, metade FineWeb e metade OpenR1-Math.

## Resultados relatados
Modelos: Llama-3.1-8B-Instruct e Qwen-2.5-7B-Instruct, com compressão de 5,82× sobre FP16.

| RULER 32k | Llama | Qwen |
|---|---|---|
| FP16 | 0,775 | 0,720 |
| AATC, 5,82× | 0,778 | 0,715 |
| KIVI, 5× | 0,763 | 0,233 |
| AATC, cerca de 7× (2 bits) | 0,735 | 0,669 |

A 1,5 bit a qualidade já cai bastante. Na ablação, a alocação adaptativa e o peso da query foram o que mais importou.

**Limites:** só duas famílias de modelos, sem otimização de sistema nem versão CUDA.

## O que muda no Lobster
Esta seção é análise minha, não do artigo.

- **Calibração** precisa de `X`, `W_K`, `W_V`, `W_O` e das queries. Com GGUF, os pesos já vêm quantizados.
- **Formato `.aatc`:** por camada, `A`, `B`, bits por canal (até 16), `s_c`, grupos, versão e hash do modelo. Sem *zero-points*.
- **Atenção sem reconstruir o cache:** como `q·(h B) = (B q)·h`, dá para transformar a query uma vez, somar os `H_V` e aplicar `B_V` só na saída.
- **RoPE (ponto em aberto):** o atalho acima não vale direto se o cache guardar chaves antes do RoPE. Verificar o que o Lobster guarda e decidir isso antes dos kernels.
- **Qwen4, Gemma 4, Qwen3.8:** não testados no artigo. O indexador do QSA não faz parte do método.
- **Dados:** incluir português e código na calibração se forem o seu uso.
- **Primeiro experimento:** reproduzir offline em uma camada, comparando a saída da atenção com F32, antes de escrever SIMD.
