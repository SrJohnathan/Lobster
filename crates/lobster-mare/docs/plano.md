# Plano Maré: uma arquitetura que não é a fórmula GPT

Data: 31/12/2026. Estado: plano e desenho. Nada treinado, nada medido.
Este documento existe para deixar uma coisa explícita desde o início:

**Maré não é um GPT com peças trocadas.**

## O que é a fórmula GPT

A fórmula GPT, que virou o padrão da indústria, é esta:

1. Cada token vira um vetor por uma tabela de embedding.
2. Pilhas de camadas idênticas de atenção completa: cada token olha para
   todos os tokens anteriores, sem exceção.
3. Para isso funcionar na geração, o passado inteiro fica guardado no KV
   cache, que cresce com o contexto.
4. Cada token gerado passa pela rede inteira, camada por camada, lendo
   praticamente todos os pesos do modelo.
5. Gera-se um token por vez, sempre, mesmo quando o próximo token é óbvio.
6. O treino otimiza uma coisa só: prever o próximo token. Custo de
   memória, bytes lidos e tempo não entram na conta.

O resultado é um modelo excelente em qualidade e estruturalmente lento:
geração sequencial, leitura do modelo inteiro por token e um cache que
cresce sem limite com o contexto. Não é falta de otimização. É o desenho.

Trocar a atenção por janela deslizante, agrupar cabeças de KV ou
quantizar os pesos melhora os números, mas continua sendo a fórmula GPT:
o passado guardado token a token, todo token pagando o preço cheio, um
token por vez.

## O que Maré faz diferente

Maré parte de outra pergunta. Não é "como prever o próximo token com o
máximo de contexto guardado", e sim:

**Como prever bem gastando o mínimo de bytes, memória e computação por
token, aprendendo o que não precisa lembrar nem computar?**

Isso muda o desenho em cinco pontos, nenhum deles cosmético:

### 1. O passado não é guardado token a token
Na fórmula GPT, lembrar é guardar: cada token passado ocupa espaço no KV
cache para sempre. Em Maré, lembrar é **comprimir e selecionar**:

- O tronco recorrente (delta net) carrega um estado fixo que resume o
  passado recente. Custo constante, não importa se o contexto tem mil ou
  um milhão de tokens.
- A memória de páginas guarda resumos de trechos que o próprio modelo
  aprendeu a considerar importantes, e lê de volta só as páginas
  relevantes para o token atual.

Um milhão de tokens de contexto viram milhares de páginas, não um milhão
de chaves. Se o modelo esquecer algo importante, é erro de aprendizado
dele, medível na agulha no palheiro, não limite estrutural do cache.

### 2. Nem todo token paga o preço cheio
Na fórmula GPT, gerar uma vírgula custa o mesmo que gerar a palavra que
decide a frase: a rede inteira, sempre. Em Maré, um roteador de
profundidade decide por token quantas camadas rodar. Token previsível sai
cedo; token difícil usa a rede inteira. Computação vira recurso alocado,
não pedágio fixo.

### 3. Capacidade sem ler tudo
No lugar do MLP denso, que lê todos os pesos a cada token, especialistas
esparsos (MoE top-2): o modelo tem muita capacidade total e lê só a
fração ativa. É a diferença entre ter uma biblioteca e carregar a
biblioteca nas costas a cada passo.

### 4. Vários tokens por passo
A cabeça MTP prevê os próximos 3 tokens, treinada junto com o tronco.
Geração especulativa nasce com o modelo, em vez de ser um segundo modelo
enxertado depois para adivinhar o que o primeiro diria.

### 5. Custo entra no treino
A perda tem três termos: qualidade da previsão, bytes ativos por token e
memória de contexto. Na fórmula GPT, velocidade é problema de quem roda o
modelo depois. Em Maré, é objetivo de quem treina: o modelo aprende o
equilíbrio entre acertar e gastar, em vez de esse equilíbrio ser imposto
depois com compressão, quantização e truques de kernel.

E o modelo nasce no formato de uso: treino ciente de quantização, pesos
mirando Q4 e páginas mirando poucos bits desde o primeiro passo.

## O que Maré ainda compartilha com o GPT, sem vergonha

Não ser a fórmula GPT não significa inventar tudo do zero:

- Continua sendo um modelo de linguagem autoregressivo: prevê tokens a
  partir do passado. É o problema certo.
- Embedding, residual, normalização e MLP continuam existindo. São peças
  boas; o problema nunca foi elas.
- O treino continua sendo gradiente sobre texto. O que muda é o que a
  perda cobra.

A diferença está em onde o passado mora, quanto cada token custa e o que
o treino otimiza. É arquitetura, não maquiagem.

## Comparação direta

| | Fórmula GPT | Maré |
|---|---|---|
| Passado | KV de todos os tokens, cresce sem limite | Estado fixo + páginas selecionadas |
| Custo por token | Rede inteira, sempre | Camadas e especialistas conforme a dificuldade |
| Pesos lidos | Quase todos, a cada token | Só os ativos (MoE top-2) |
| Geração | Um token por vez | MTP: até 3 tokens previstos por passo |
| Objetivo de treino | Só prever o próximo token | Prever + custo em bytes + custo de memória |
| Formato | Quantizado depois, perdendo qualidade | Nasce quantizado (treino ciente) |
| Contexto longo | Cache gigante relido a cada token | Estado constante + páginas relevantes |

## Plano de construção

Cada etapa só avança com medição contra a anterior, na mesma régua:
perplexidade, agulha no palheiro e tokens por segundo, mesmo dado e
mesmo orçamento de treino. Modelo pequeno, a partir de 10M de parâmetros,
não serve para qualidade final; serve para medir qualidade por byte lido,
que é a pergunta que decide o desenho antes de escalar.

1. **Controle GPT.** Transformer puro do mesmo tamanho. Sem ele, não dá
   para saber se a arquitetura nova ganhou ou se o treino foi melhor.
2. **Tronco recorrente + atenção periódica.** O híbrido simples: prova
   quanto a recorrência custa em qualidade e ganha em memória.
3. **Memória de páginas** no lugar da atenção periódica. A aposta central:
   lembrar por seleção aprendida, não por armazenamento total.
4. **Computação adaptativa.** Roteador de profundidade com termo de custo
   na perda.
5. **MoE, MTP e quantização ciente**, uma peça por vez, medindo cada
   entrada.

Critério de saída: se uma peça não ganhar do controle em qualidade por
byte, ela sai do desenho e o motivo fica registrado. Arquitetura própria
se prova por ablação, não por manifesto.

## Riscos, ditos antes

- A memória de páginas pode aprender a guardar o que é fácil, não o que
  importa. A agulha no palheiro é o teste que denuncia.
- O roteador de profundidade pode colapsar: sempre usar tudo, ou sempre
  pular. O termo de custo precisa de calibração.
- Recorrência comprime com perda; recuperação exata de detalhe antigo é
  onde ela sofre, e é para isso que as páginas existem.
- Juntar tudo de uma vez impediria saber qual peça quebrou. Por isso a
  ordem acima, sem atalho.

## Resumo em uma frase

GPT guarda tudo, computa tudo e gera um token por vez; Maré aprende o que
guardar, quanto computar e prevê vários tokens, com o custo dentro do
treino. É outra fórmula, não uma variação da mesma.

## Fórmulas do desenho

Notação: `x_t` é o vetor do token `t`, `d` a dimensão do modelo,
`S_t` o estado recorrente, `P` o conjunto de páginas de memória.

### Tronco recorrente (regra delta com portão)

Cada camada recorrente projeta chave, valor e consulta do token:

```text
q_t = W_q x_t,   k_t = W_k x_t,   v_t = W_v x_t
beta_t = sigmoid(W_beta x_t)          (força de escrita, 0 a 1)
alpha_t = sigmoid(W_alpha x_t)        (esquecimento, 0 a 1)
```

O estado é uma matriz `S` de tamanho `d x d` por cabeça, atualizada pela
regra delta: primeiro apaga o que a chave nova sobrescreve, depois
escreve o valor novo. O portão `alpha` decai o passado distante.

```text
S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
o_t = S_t q_t
```

Custo por token constante e memória fixa: `S` não cresce com o contexto.
É a diferença estrutural para o KV cache, que guarda um par `(k, v)` por
token passado e relê todos a cada geração.

### Memória de páginas

A cada `n` tokens (ex.: 64), a camada de memória decide se o trecho vira
página. Um resumo aprendido do trecho e uma chave de busca são gravados:

```text
resumo_j = f(x_{j*n+1..(j+1)*n})       (vetor de dimensão d)
chave_j  = W_p resumo_j
```

Na leitura, o token atual pontua as páginas pelo indexador e lê só as
`m` melhores (ex.: m = 8), com atenção apenas sobre elas:

```text
score_j = (W_i x_t) . chave_j / sqrt(d)
leitura_t = soma_{j nas top-m} softmax(score_j) * resumo_j
```

Em contexto de `T` tokens, o número de páginas é no máximo `T / n`, e a
leitura por token é sobre `m` páginas, não sobre `T` chaves. O que vira
página e o que é lido são aprendidos; a perda cobra o erro quando a
página certa não foi guardada ou não foi lida.

### Computação adaptativa

Um roteador leve produz, por token e por camada, a probabilidade de
executar a camada:

```text
g_{t,l} = sigmoid(w_l . x_t + b_l)
```

No treino usa-se a saída ponderada e um termo de custo proporcional ao
número esperado de camadas executadas; na inferência, camada com
`g` abaixo do limiar é pulada de verdade:

```text
custo_computacao = soma_l g_{t,l}
```

### MoE esparso

No lugar do MLP denso, `E` especialistas e roteador top-k (k = 2):

```text
r_t = softmax(W_r x_t)
y_t = soma_{e nas top-k} r_{t,e} * MLP_e(x_t)
```

Capacidade total de `E` especialistas, bytes lidos de apenas `k` por
token. Perda auxiliar de balanceamento evita especialista morto ou
sobrecarregado.

### MTP (prever vários tokens)

Cabeças auxiliares preveem os próximos `H` tokens (H = 3) a partir do
estado do tronco:

```text
L_mtp = soma_{h=1..H} lambda_h * CE(cabeca_h(estado_t), token_{t+h})
```

Na geração, as previsões das cabeças viram rascunhos verificados em lote
pelo tronco: speculative decoding sem modelo rascunho separado.

### Perda total com custo

```text
L = L_previsao
  + lambda_b * bytes_ativos_por_token
  + lambda_m * memoria_de_contexto
  + lambda_c * custo_computacao
  + L_balanceamento_moe
```

`bytes_ativos_por_token` conta os pesos realmente lidos (camadas
executadas e especialistas escolhidos), na precisão de uso.
`memoria_de_contexto` conta estado recorrente mais páginas guardadas.
Os `lambda` são o botão do equilíbrio: `lambda = 0` reproduz o treino
clássico; subir os lambdas troca qualidade por velocidade de forma
medida, não acidental.

### Quantização ciente

Pesos e páginas são quantizados na passagem para frente e o gradiente
atravessa a quantização com straight-through estimator:

```text
w_q = quantizar(w)        (frente: valor quantizado)
dL/dw = dL/dw_q           (trás: gradiente como se não houvesse quantização)
```

O modelo aprende já no formato Q4 de uso, em vez de perder qualidade na
quantização posterior.

## Detalhes do protótipo Maré-1

Alvo: cerca de 10M de parâmetros totais, o mínimo para a régua fazer
sentido. Conta aproximada, a confirmar na implementação:

| Peça | Configuração | Parâmetros aprox. |
|---|---|---|
| Embedding (amarrado com a saída) | vocabulário 8.192 x dim 224 | 1,84M |
| Projeções do tronco | 12 camadas x 4 x 224 x 224 | 2,41M |
| MoE | 12 camadas x 4 especialistas, oculto 160 | 5,16M |
| Roteadores, portões, normas, MTP | estimativa | ~0,4M |
| **Total** | | **~9,8M** |

- Dimensão `d = 224`, 12 camadas em padrão 3 recorrentes para 1 de
  memória de páginas.
- MoE com 4 especialistas por camada, top-2: lê metade dos especialistas
  por token. Ativos por token, somando tronco e especialistas escolhidos,
  ficam em torno de metade do total, antes da computação adaptativa.
- Página a cada 64 tokens, leitura top-8 páginas por token na camada de
  memória.
- MTP com H = 3 cabeças.
- Contexto de treino inicial: 4k tokens, com teste de agulha em 4k, 16k e
  64k por extrapolação do estado e das páginas.
- Régua contra GPT puro e híbrido simples de mesmo tamanho, mesmo dado,
  mesmo orçamento: perplexidade, agulha no palheiro, tok/s e bytes
  ativos por token.
