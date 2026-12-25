# Investigação do pool CPU

## Método

Windows, i5-13400F, TinyLlama 1.1B Q8_0, builds release do Lobster e
llama.cpp `0fd7adf` (`GGML_NATIVE=OFF`). Foram alternados Lobster e
llama.cpp em cinco rodadas por configuração. Prefill de 32 tokens e decode
de 16 tokens com profundidade inicial 32. O llama.cpp usa KV F32 e CPU.
Os tokens sintéticos e o procedimento de geração dos dois programas diferem.
Frequência, carga de fundo e temperatura não foram fixadas.

O Windows identificou P-cores nos pares lógicos 0/1, 2/3, 4/5, 6/7, 8/9 e
10/11. A máscara `0x555` permite apenas 0, 2, 4, 6, 8 e 10.
Na amostragem, o processo Lobster e seus workers tinham máscara `0x555`,
podendo migrar entre esses P-cores. O llama.cpp com `--cpu-strict 1`
apresentou também máscaras individuais `0x1, 0x4, 0x10, 0x40, 0x100,
0x400`. Portanto as condições de elegibilidade eram iguais, mas a política
de fixação por thread diferia. Nenhuma afinidade é aplicada pelo Lobster
por padrão.

## Comparação intercalada

Tokens/s de decode, mediana e faixa de cinco rodadas. A divisão fixa usou
100 µs de spin nos workers. A dinâmica usou park imediato nos workers e
chunks de até 64 unidades. O chamador manteve até 100 µs de spin.

| Configuração | Lobster mediana (mín–máx) | llama.cpp mediana (mín–máx) |
| --- | ---: | ---: |
| Fixa, 4, livre | 10,72 (9,77–12,12) | 20,69 (19,69–21,45) |
| Fixa, 6, livre | 9,61 (8,96–9,81) | 21,06 (18,12–21,81) |
| Dinâmica, 4, livre | 12,14 (10,63–22,18) | 20,68 (17,89–23,96) |
| Dinâmica, 6, livre | 12,78 (11,94–23,90) | 20,88 (20,34–24,45) |
| Fixa, 6, P-cores | 16,48 (14,37–22,23) | 18,21 (16,37–22,62) |
| Dinâmica, 6, P-cores | 20,58 (18,89–24,09) | 17,97 (16,54–24,45) |

Seis threads superaram quatro na mediana Q8 sem afinidade nesta série.
Uma série adicional Q4_K_M, com prompt 16 e geração 8, mediu 25,15 tok/s
com quatro e 24,11 com seis na configuração dinâmica. O objetivo ainda não
está demonstrado para todos os modelos ou janelas de carga.

## Spin e chunks

Em três rodadas sem afinidade, com seis threads Q8, as medianas de decode
foram as seguintes.

| Spin dos workers | Fixa | Dinâmica |
| --- | ---: | ---: |
| 0 µs | 10,28 | 12,22 |
| 25 µs | 9,66 | 11,33 |
| 100 µs | 9,20 | 11,05 |
| 500 µs | 7,55 | 7,92 |

Outra série de cinco rodadas com park imediato comparou limites de chunk.

| Limite | 4 threads | 6 threads |
| --- | ---: | ---: |
| 1 | 19,01 | 21,21 |
| 8 | 20,25 | 23,71 |
| 64 | 22,07 | 24,34 |

A variação entre séries foi grande. Os valores são medições locais, sem
garantia de desempenho em outras máquinas.

## Diagnóstico com fixação individual

Uma série adicional fixou externamente as seis threads mais antigas do CLI
em máscaras individuais. O auxiliar verifica o sucesso de cada chamada
de afinidade, mas não identifica os workers pelo nome. A fixação ocorre após
o início do processo e o monitor pode interferir na medição.

Em cinco pares, o decode Q8 do Lobster teve mediana de 15,85 tok/s
(10,27–18,78) e o llama.cpp 18,22 tok/s (17,65–21,14). Use esta série
como diagnóstico complementar.

## Tempo por worker

Com `LOBSTER_POOL_PROFILE=1`, o pool escreve estatísticas em stderr ao
encerrar. `work_ns` mede tempo de parede dentro da tarefa, incluindo
preempção. `idle_ns` mede o intervalo entre tarefas, incluindo espera por
outros trabalhos do runtime. `barrier_ns` mede a espera do chamador pela
conclusão dos workers. A espera dos workers por uma nova geração aparece em
`idle_ns`. `slack_ns` acumula a diferença entre o término de cada tarefa e
o último término da geração. Essa diferença indica espera potencial na
barreira e se sobrepõe a outras métricas. A instrumentação acrescenta custo
e fica desativada por padrão.

Exemplo Q8, seis threads, dinâmica, spin 0, uma execução instrumentada.

| Worker | Trabalho (s) | Espera entre tarefas (s) | Espera do chamador (s) | Diferença até último término (s) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 2,632 | 0,693 | 0,136 | 0,127 |
| 1 | 2,471 | 0,992 | 0 | 0,145 |
| 2 | 2,673 | 0,790 | 0 | 0,127 |
| 3 | 2,648 | 0,815 | 0 | 0,134 |
| 4 | 2,677 | 0,786 | 0 | 0,138 |
| 5 | 2,691 | 0,771 | 0 | 0,121 |

## Reprodução

Após compilar o CLI em release, execute na raiz com caminhos locais.

```powershell
cargo build --release -p lobster-cli
$model = "E:\tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
$llama = "target/gemma4-reference/bin/Release/llama-bench.exe"
.\scripts\check-bench-affinity.ps1 -Model $model -LlamaBench $llama
.\scripts\bench-pool.ps1 -Model $model -LlamaBench $llama -Rounds 5 -Candidate
.\scripts\bench-pool-spin.ps1 -Model $model -Rounds 3
.\scripts\bench-pool-chunks.ps1 -Model $model -Rounds 5
.\scripts\bench-pool-pinned.ps1 -Model $model -LlamaBench $llama
```

Resultados ficam em `target/pool-bench`. Para comparar manualmente, use
`LOBSTER_POOL_SCHEDULE=fixed`, `LOBSTER_POOL_SPIN_US=100` e
`LOBSTER_POOL_CHUNK=64`. O padrão atual usa distribuição dinâmica e park
imediato dos workers nos produtos quantizados. Operações densas mantêm sua
divisão anterior.
