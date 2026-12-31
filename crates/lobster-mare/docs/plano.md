# Plano Maré: uma arquitetura que não é a fórmula GPT

Data: 31/12/2026. Estado: desenho. Nada treinado nem medido.

**Maré não é um GPT com peças trocadas.** Este plano deixa isso explícito,
define a aposta central e a ordem de prova, uma peça por vez.

## 0. Regras para IAs (obrigatórias)

1. Maré não é um transformer GPT. Não substitua uma peça por uma
   "equivalente" conhecida.
2. Não armazene KV por token. Exceção: os controles C0 e C2.
3. Não troque a memória de páginas por atenção completa ou janela
   deslizante.
4. O estado recorrente é atualizado em **todo** token, mesmo quando algo
   é pulado.
5. Os controles são obrigatórios e não seguem as regras 1 a 3 onde a
   definição deles exigir.
6. Uma peça por vez. Não avance sem cumprir o aceite da etapa.
7. Se algo não puder ser implementado como descrito, **pare e pergunte**.
8. Não declare ganho sem medição.

## 1. Por que não é a fórmula GPT

A fórmula GPT é: atenção completa sobre todos os tokens anteriores, o
passado inteiro guardado no KV cache crescendo com o contexto, cada token
gerado passando pela rede inteira e lendo quase todos os pesos, um token
por vez, e treino otimizando só a previsão do próximo token. Qualidade
excelente, lentidão estrutural: geração sequencial, bytes de peso por
token e cache sem limite. Janela deslizante, GQA ou quantização melhoram
os números sem mudar a fórmula.

Maré parte de outra pergunta:

**Como prever bem gastando o mínimo de bytes, memória e computação por
token, aprendendo o que não precisa lembrar nem computar?**

| | Fórmula GPT | Maré |
|---|---|---|
| Passado | KV de todos os tokens | Estado fixo + páginas recalculadas por IDs |
| Custo por token | Rede inteira, sempre | Camadas e especialistas conforme a dificuldade |
| Pesos lidos | Quase todos | Só os ativos (MoE top-2) |
| Geração | Um token por vez | MTP depois da aposta central provada |
| Treino | Só prever o próximo token | Prever + custo em bytes, memória e computação |
| Formato | Quantizado depois | Nasce quantizado (treino ciente, etapa posterior) |

O que continua igual, sem vergonha: modelo de linguagem autoregressivo,
embedding, residual, normalização, gradiente sobre texto. A diferença
está em onde o passado mora, quanto cada token custa e o que o treino
cobra.

## 2. Pergunta central

Uma memória de páginas aprendida consegue lembrar detalhes distantes
gastando muito menos que um KV completo?

Essa é a aposta. O resto só entra depois de respondida.

## 3. Peças da primeira versão

### 3.1 Tronco delta com portão

`q, k, v, α, β` são projeções de `x_t`. **`k` é normalizado (L2).**
Proposta inicial: 4 cabeças de 56.

```text
q_t = W_q x_t,   k_t = W_k x_t,   v_t = W_v x_t
beta_t = sigmoid(W_beta x_t)     (força de escrita, 0 a 1)
alpha_t = sigmoid(W_alpha x_t)   (esquecimento, 0 a 1)

S_t = α_t · S_{t-1} (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ
o_t = S_t q_t
```

O estado `S` é fixo e atualizado em todo token: custo e memória
constantes, não importa o tamanho do contexto. É a diferença estrutural
para o KV cache, que guarda um par `(k, v)` por token passado e relê
todos a cada geração.

### 3.2 Memória de páginas

**Escrita:** a cada 64 tokens, **toda** página é guardada, sem decidir o
que descartar na primeira versão. Cada página tem:

- os 64 IDs (u16, 128 bytes);
- M vetores-resumo, que geram as chaves de busca (testar M = 1 e M = 4).

Guardar IDs em vez de só resumo é o ponto: a página não confia numa
compressão com perda para lembrar o detalhe, ela recalcula o detalhe
quando ele é pedido.

**Leitura:**

1. Pontuar as páginas e escolher as 8 melhores.
2. Recalcular K e V a partir dos IDs com um codificador pequeno, só
   dentro de cada página, com posições.
3. Fazer atenção nesses até 512 tokens.
4. Descartar o que foi recalculado.

Só páginas já fechadas são lidas; o trecho atual fica por conta do
estado delta.

```text
score_j = (W_i x_t) . chave_j / sqrt(d)
leitura_t = atenção(x_t, K e V recalculados das top-8 páginas)
```

**Treino da seleção:** o top-8 não tem gradiente sozinho. Na tarefa
sintética, usar perda auxiliar com a página correta conhecida. No modelo
de linguagem, começar com softmax sobre todas as páginas e passar
gradualmente ao top-8. Medir a diferença entre os dois.

**Custo de leitura, vigiado desde o início:** pontuar todas as páginas e
fazer atenção em até 512 tokens recalculados, em 3 camadas, a cada token,
pode comer em computação o ganho de memória. A régua conta bytes lidos
incluindo o recálculo e também FLOPs de leitura por token.

### 3.3 MoE esparso (etapa E3)

4 especialistas SwiGLU (3 matrizes), oculto 160, top-2, com perda de
balanceamento.

```text
r_t = softmax(W_r x_t)
y_t = soma_{e nas top-2} r_{t,e} * MLP_e(x_t)
```

Capacidade de 4 especialistas, bytes lidos de 2 por token.

## 4. Protótipo Maré-1

- Vocabulário 8.192, **dimensão 224**, embedding amarrado à saída.
  (Vocabulário grande em modelo pequeno come o orçamento: 32k x 256 já
  seriam 8,2M só de embedding.)
- 12 camadas: 3 delta para 1 de páginas.
- Cerca de 10M de parâmetros. Contar pelo código, incluindo o
  codificador de páginas, onde parâmetro escondido mora.

Conta aproximada, a confirmar na implementação:

| Peça | Configuração | Parâmetros aprox. |
|---|---|---|
| Embedding amarrado | 8.192 x 224 | 1,84M |
| Projeções do tronco | 12 camadas x 4 x 224 x 224 | 2,41M |
| MoE (E3) | 12 camadas x 4 especialistas, oculto 160 | 5,16M |
| Roteadores, portões, normas, codificador | estimativa | ~0,4M |
| **Total** | | **~9,8M** |

Memória estimada a 64k tokens, por camada de páginas, com M = 4 em F32:
cerca de 4 MB. Um KV completo de 12 camadas e dimensão 224 ficaria perto
de 1,4 GB. O estado delta das 9 camadas, perto de 0,5 MB.

Contexto de treino inicial: 4k tokens. Agulha a 16k e 64k é
extrapolação, reportada separada.

## 5. Controles

| Nome | O que é |
|---|---|
| C0 | GPT puro, mesmo tamanho |
| C1 | Só delta net |
| C2 | Delta + atenção completa periódica |

Sem controle, qualquer resultado é anedota: não dá para saber se a
arquitetura ganhou ou se o treino foi melhor.

## 6. Etapas

### E0: Tarefa sintética de memória
Pares chave e valor com distâncias de 256, 1k, 4k, 16k e 64k. Só memória
de páginas e delta.
**Aceite:** recuperação da página certa no top-8 ≥ 95% e acerto do valor
acima de C1 nas distâncias longas. Comparar resumo puro com recálculo por
IDs.

### E1: Controles
Treinar C0, C1 e C2.
**Aceite:** perdas estáveis e régua reproduzível.

### E2: Maré com páginas
Delta + páginas no modelo de linguagem.
**Aceite:** a 64k, acerta a agulha onde C1 falha, com perplexidade até 5%
pior que C2, memória muito abaixo do KV completo e FLOPs de leitura por
token dentro do orçamento registrado.

### E3: MoE
**Aceite:** mais qualidade por byte lido que a versão densa.

### E4: depois, uma por vez
Decisão aprendida do que guardar, quantização ciente, MTP e computação
adaptativa.

- **MTP:** cabeças prevendo os próximos 3 tokens,
  `L_mtp = soma_h lambda_h * CE(cabeca_h(estado_t), token_{t+h})`;
  salvar o estado delta para desfazer rascunhos rejeitados.
- **Adaptativa:** roteador `g_{t,l} = sigmoid(w_l . x_t + b_l)` pode
  pular o MoE ou a saída da camada, nunca a escrita no estado.
- **Quantização ciente:** frente quantizada, gradiente atravessando com
  straight-through estimator. O modelo nasce Q4.
- **Custos (λ):** perda total
  `L = L_previsao + lambda_b * bytes_ativos + lambda_m * memoria + lambda_c * computacao`;
  começar em zero e subir aos poucos. Os lambdas são o botão do
  equilíbrio entre acertar e gastar.

## 7. Régua

- Mesmos dados, mesmo orçamento de treino, **3 sementes** por
  configuração; reportar média e variação.
- Perplexidade, agulha no palheiro, tokens por segundo, bytes lidos por
  token (incluindo o recálculo), FLOPs de leitura por token e memória de
  contexto.
- Agulha a 16k e 64k com treino em 4k é extrapolação: reportar separado.
- Modelo de 10M não serve para qualidade final; serve para medir
  qualidade por byte lido, que é a pergunta que decide o desenho antes de
  escalar.

## 8. Critério de saída e riscos

Peça que não ganha em qualidade por byte sai, com o motivo registrado. Se
as páginas falharem na E0 mesmo com recálculo, rever o desenho antes de
treinar qualquer modelo de linguagem.

Riscos ditos antes: a seleção de páginas pode aprender a guardar e ler o
que é fácil, não o que importa, e a agulha é o teste que denuncia; o
roteador adaptativo pode colapsar para sempre usar tudo ou sempre pular;
recorrência comprime com perda e recuperação exata é onde ela sofre, que
é para isso que as páginas existem; juntar tudo de uma vez impediria
saber qual peça quebrou, por isso a ordem das etapas, sem atalho.

## 9. Trabalhos próximos

Ler antes da E0: Memorizing Transformers, Compressive Transformer e
trabalhos de redes delta. O que a Maré precisa demonstrar de próprio é a
combinação de estado fixo, páginas recalculadas a partir de IDs e custo
no treino.

## Resumo em uma frase

GPT guarda tudo, computa tudo e gera um token por vez; Maré aprende o
que guardar, quanto computar e, depois da aposta central provada, prevê
vários tokens, com o custo dentro do treino. É outra fórmula, não uma
variação da mesma.
