# Maré: arquitetura nativa em orçamento de bytes

Data: 31/12/2026. Estado: proposta de desenho, nada treinado nem medido.
Contexto: conversa sobre velocidade das LLMs atuais e um protótipo mínimo
de 10M de parâmetros. Nome dado pelo Muse; lagosta vive na maré.

## Tese

O próximo salto de velocidade não vem de kernel melhor, vem de o modelo
aprender o que não precisa lembrar nem computar. Maré é um modelo nativo
em orçamento de bytes: desde o treino, ele sabe quanto custa gerar um
token e é penalizado por gastar bytes à toa. Velocidade como objetivo de
treino, não como otimização depois.

Os três gargalos estruturais que o desenho ataca:

1. **Geração sequencial**: um token por vez. Atacado com MTP nativo.
2. **Bytes de peso por token**: modelo denso lê quase tudo por token;
   decode é limitado por banda de memória. Atacado com MoE esparso e
   computação adaptativa.
3. **KV crescendo com o contexto**: cada token relê o passado. Atacado
   com tronco recorrente e memória de páginas.

## Peças do desenho

### Tronco recorrente com memória episódica
A maioria das camadas é delta net com estado fixo: contexto longo barato,
decode de custo constante. No lugar de atenção completa periódica, uma
**memória de páginas**: o modelo aprende a escrever resumos de trechos
importantes numa memória externa pequena e a ler de volta só as páginas
relevantes, com indexador treinado junto. A unidade guardada não é o
token, é a página comprimida que o modelo decidiu guardar. Em 1M de
contexto, guardam-se milhares de páginas, não um milhão de chaves.

### Computação adaptativa por token
Um roteador leve decide, por token, quantas camadas rodar. Token fácil
sai cedo; token difícil usa a rede inteira. Hoje todo token paga o mesmo
preço, o que é desperdício estrutural. O treino tem termo de custo na
perda: errar custa, gastar camada também custa.

### MoE pequeno e honesto
Especialistas esparsos no lugar do MLP denso, top-2, balanceamento de
carga desde o início. Capacidade sem ler tudo por token.

### MTP de verdade
Cabeças prevendo os próximos 3 tokens, treinadas juntas, para speculative
decoding nascer com o modelo e não ser enxerto.

### Quantização no treino
Pesos treinados já mirando Q4; páginas de memória já mirando poucos bits.
O modelo nasce no formato que o Lobster roda.

### Perda com três termos
Qualidade da previsão, custo em bytes ativos por token e custo de memória
de contexto. O modelo aprende o equilíbrio em vez de ele ser imposto
depois com compressão.

## Protótipo Maré-1 (10M)

- Vocabulário 8k, dimensão 320, embedding amarrado com a saída.
  (Vocabulário grande em modelo pequeno come o orçamento: 32k x 256 já
  seriam 8,2M só de embedding.)
- 12 blocos em padrão 3 recorrentes para 1 de memória.
- MoE top-2 no lugar do MLP denso.
- Cabeça MTP de 3 tokens.
- Régua: perplexidade, agulha no palheiro e tok/s, contra GPT puro e
  híbrido simples do mesmo tamanho, mesmo dado, mesmo orçamento de
  treino. Modelo de 10M não serve para qualidade; serve para medir qual
  arquitetura entrega mais qualidade por byte lido.

## Ordem de construção (ablação, uma peça por vez)

1. GPT puro de controle.
2. Híbrido simples: recorrente + atenção periódica.
3. Memória de páginas no lugar da atenção periódica.
4. Computação adaptativa.
5. MoE, MTP e quantização ciente, medindo cada entrada.

Se o conjunto ganhar do controle em qualidade por byte lido, é uma
arquitetura própria, não uma colagem.

## Pacotes de treinamento previstos

- `train-data`: limpeza, deduplicação, mistura, empacotamento de
  sequências sem padding.
- `train-tokenizer`: BPE no corpus real, vocabulário dimensionado ao
  modelo.
- `train-model`: arquitetura configurável (denso, MoE, híbrido, memória
  de páginas, MTP), interruptores para ablação barata.
- `train-optim`: AdamW fundido, schedule, precisão mista, clipping,
  checkpoint retomável.
- `train-eval`: perplexidade, agulha, tarefas pequenas, mesma régua
  sempre.
- `train-export`: GGUF nos tipos que o Lobster já lê, com quantização
  ciente.

## Riscos honestos

- Memória de páginas aprendida pode virar indexador burro: guardar o que
  é fácil de guardar, não o que importa.
- Computação adaptativa pode colapsar para sempre usar tudo ou sempre
  pular.
- Juntar cinco ideias novas de uma vez viola a regra da ablação; por isso
  a ordem acima.
- Recorrência comprime o passado com perda; recuperação exata continua
  sendo o teste que separa (agulha no palheiro).
