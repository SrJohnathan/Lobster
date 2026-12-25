# Diagnóstico de CPU para TinyLlama Q8_0

## Método

Windows, i5-13400F, 6 threads sem afinidade quando indicado, plano
Equilibrado. TinyLlama Q8_0, prompt 32, geração 128, contexto 256,
kernel F32 anterior, spin zero. Foram executadas três rodadas
intercaladas por combinação de 4/6 threads e divisão fixa/dinâmica.
A instrumentação é opcional e altera o custo da execução.

O perfil mede tempo de parede dentro das tarefas, intervalo entre tarefas,
espera do chamador e diferença entre o término de cada worker e o último
término da geração. Os tempos incluem preempção. Intervalos de espera e
folga podem se sobrepor. O perfil agrega prefill e decode e não mede
diretamente tempo de CPU por worker.

## Perfil do pool

| Configuração | Decode mediano (tok/s) | Folga média mediana por worker (s) | Espera mediana do chamador (s) |
| --- | ---: | ---: | ---: |
| Fixa, 4 | 13,68 | 1,25 | 1,22 |
| Fixa, 6 | 9,40 | 3,82 | 3,71 |
| Dinâmica, 4 | 13,68 | 0,34 | 0,36 |
| Dinâmica, 6 | 21,95 | 0,21 | 0,22 |

A divisão dinâmica reduziu a folga acumulada. O ganho em tok/s varia
consideravelmente entre rodadas. Os valores de espera abrangem a execução
inteira. Dados por worker em `target/q8-long/pool-profile.json`.

Em três rodadas adicionais sem instrumentação, as medianas de decode
foram 9,58 tok/s (fixa 4), 9,63 (fixa 6), 10,90 (dinâmica 4) e
11,03 (dinâmica 6). A faixa da dinâmica 6 foi 9,22–11,85 tok/s.
A divisão dinâmica já é o padrão e permanece ativa. Os dados sem perfil
estão em `target/q8-long/pool-uninstrumented.json`.

## Leitura sequencial

O exemplo `memory_bandwidth` lê um buffer de 512 MiB quatro vezes por
rodada, com soma inteira verificada e threads sem afinidade. Cinco
rodadas intercaladas, GB/s decimais. Inclui sincronização e término das
threads no intervalo medido.

| Threads | Mediana GB/s | Mínimo | Máximo |
| --- | ---: | ---: | ---: |
| 1 | 11,13 | 10,49 | 12,58 |
| 4 | 19,89 | 18,24 | 20,97 |
| 6 | 20,60 | 14,17 | 20,89 |
| 10 | 19,47 | 18,28 | 21,16 |
| 16 | 19,97 | 13,07 | 21,22 |

A leitura sequencial apresentou pouco ganho acima de quatro threads nesta
janela. O exemplo mede vazão efetiva de leitura com redução, sem contadores
do controlador de memória. A variação de carga e clock limita a comparação.

Os tensores Q8_0 do modelo, excluindo a tabela de embeddings, somam
1.099.071.488 bytes. Uma passagem lógica por esses pesos por token
corresponde a cerca de 12,0 GB/s a 10,93 tok/s ou 25,0 GB/s a 22,7 tok/s.
A estimativa não mede tráfego real de DRAM e exclui outros dados.
A diferença frente ao teste de leitura impede usar sua mediana como
limite físico. O comportamento é compatível com pressão de memória,
além de custos de sincronização e escalonamento.

## Reprodução

```powershell
cargo run --release -p lobster-core-cpu --example memory_bandwidth -- 512
cargo build --release -p lobster-cli
.\scripts\bench-q8-pool-profile.ps1 -Model caminho.gguf -Lobster .\target\release\lobster.exe -Rounds 3
.\scripts\bench-q8-pool-profile.ps1 -Model caminho.gguf -Lobster .\target\release\lobster.exe -Rounds 3 -NoProfile
```
