# AATC no Lobster: leitura do estudo e adaptações propostas

Data: 31/12/2026. Contexto: `docs/aatc.md` e
`docs/prompt-kv-cache-extremo.md` no repositório do Lobster.
Isto é análise e proposta, não decisão nem resultado medido.

## Leitura do estudo

Fonte: Laus, Verdun, Wang, Calmon, Krahmer, *KV Cache Compression
Through the Lens of Transform Coding*, arXiv:2608.14191 (ago/2026).

A base é sólida: transform coding com alocação de bits ponderada pelo
impacto na saída da atenção é a formulação certa do problema. O ganho
contra métodos de bits uniformes por canal (ex.: KIVI) vem da alocação
adaptativa e do peso da query, como a ablação do artigo mostra.

O que não se deve assumir: os 5,82x sobre FP16 se repetirem no Qwen4.
Foram dois modelos densos (Llama-3.1-8B, Qwen2.5-7B), sem indexador,
sem delta net, calibração em wikitext2/FineWeb/OpenR1-Math. No Qwen4 é
hipótese a falsificar barato: uma camada, offline, saída da atenção
contra F32, antes de kernel, formato `.aatc` ou subcomando.

## Conta teórica de memória (Qwen4)

K/V das 10 camadas QSA: 10.240 valores/token, 20 KiB/token em FP16.
Indexador: ~3,1 KiB/token em F16, fora do método AATC original.

| Contexto | K/V FP16 | K/V AATC (5,82x) | + indexador q4_0 | + indexador F16 |
|---|---|---|---|---|
| 320k | 6,25 GiB | ~1,07 GiB | ~1,3 GiB | ~2,05 GiB |
| 1M | 20 GiB | ~3,44 GiB | ~4,2 GiB | ~6,6 GiB |

Contra as metas do prompt de KV extremo em 1M (obrigatória até 8 GiB,
ambiciosa até 4 GiB): a obrigatória fecharia com folga; a ambiciosa só
fecha se o indexador também for comprimido, não só o K/V. Janela recente
em precisão total e escalas por canal adicionam um pouco. A 2 bits
(~7x) o artigo já mostra queda de qualidade.

## Adaptações propostas à fórmula original

1. **Transformada ciente do RoPE.** Se o cache guarda chave pós-RoPE, a
   covariância dos canais gira com a posição e uma transformada fixa pode
   degradar em contexto longo, justamente onde o método seria usado.
   Guardar a chave pré-RoPE no espaço transformado e aplicar a rotação no
   lado da query, ou restringir a transformada a blocos que respeitam os
   pares e as seções do IMRoPE. Decidir antes dos kernels.

2. **Peso incluindo o indexador.** No artigo todo token compete na
   atenção; no Qwen4 o QSA só lê o subconjunto que o indexador escolhe.
   O peso de um canal deveria incluir a probabilidade de o bloco ser
   selecionado, e as chaves do indexador deveriam entrar na mesma
   alocação de bits: em 1M elas são a diferença entre fechar ou não a
   meta de 4 GiB.

3. **Objetivo até os logits, não só até a saída da atenção.** Medir
   sensibilidade propagada, nem que seja por aproximação: camadas cujos
   erros se amplificam no tronco merecem mais bits que camadas cujo erro
   morre no residual. A proteção das três primeiras camadas no artigo é
   um remendo disso.

4. **Custo de kernel dentro da alocação.** Bits variáveis por canal
   (0 a 16) são ótimos no papel e ruins de empacotar e ler rápido.
   Colocar um termo de custo computacional na otimização e restringir a
   alocação a poucos níveis, agrupando canais com o mesmo número de
   bits. Perde um pouco de taxa-distorção, ganha formato que AVX2 e
   Vulkan leem sem sofrer.

5. **Fundir a transformada nas projeções.** Como `W = A B` e o cache
   guarda `H = X A`, trocar `W_K` por `A` na projeção e aplicar `B` só
   na query; idem `B_V` fundido no `W_O`. A matriz densa deixa de ser
   custo extra por token e vira a própria projeção. Sem isso o AATC
   economiza memória e cobra em tempo, no orçamento dos 59 ms/token da
   meta de 17 tok/s.

6. **Calibração no modelo quantizado e no uso real.** Calibrar com os
   pesos do GGUF já desquantizados, rodando o próprio Lobster, com
   português, código e tool calls na mistura. A transformada aprende a
   distribuição que vai ver; calibrar em inglês de wikitext e usar em
   código encolhe o ganho.

## Resumo

Manter o coração (descorrelação + water-filling ponderado) e mudar o
entorno: RoPE, indexador, sensibilidade propagada, formato amigável a
kernel e fusão nas projeções. É a diferença entre reproduzir o artigo e
fazer a versão que sobrevive ao Qwen4 na RX 7600.
