# crates/train

Crates de treinamento do Lobster, criados para a arquitetura Maré
(`crates/lobster-mare/docs/plano.md`). Ficam fora dos membros do workspace
por enquanto: entram um por vez, quando a etapa correspondente começar.

Ordem de construção, seguindo o plano:

1. `tensor` e `autograd`: fundação numérica com testes de referência e
   gradiente por diferenças finitas. Nada treina antes disso estar confiável.
2. `data` e `tokenizer`: corpus, tarefa sintética E0 e BPE de 8.192.
3. `model` e `optim`: controles C0, C1 e C2 primeiro, Maré depois.
4. `eval`: a régua, desde a primeira etapa.
5. `export`: GGUF para o Lobster rodar o que foi treinado.

Regra do plano que vale aqui: uma peça por vez, aceite medido antes de
avançar, e nenhum ganho declarado sem benchmark reproduzível.
