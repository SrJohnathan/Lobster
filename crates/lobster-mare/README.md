# lobster-mare

Maré: arquitetura de LLM nativa em orçamento de bytes. O modelo aprende,
desde o treino, o que não precisa lembrar nem computar: tronco recorrente
com memória de páginas, computação adaptativa por token, MoE esparso,
MTP nativo e quantização ciente.

Estado: desenho e configuração do protótipo Maré-1 (10M de parâmetros).
Nada treinado nem medido ainda. O plano, com a explicação de por que Maré
não é a fórmula GPT, está em [`docs/plano.md`](docs/plano.md); o desenho
completo, a ordem de ablação e os riscos estão em
[`docs/arquitetura.md`](docs/arquitetura.md).
