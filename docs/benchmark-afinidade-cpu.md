# Afinidade de CPU no i5-13400F

Teste exploratório com TinyLlama 1.1B Q8_0, Windows, Lobster release,
prompt de 32 tokens, geração de 16, contexto 64. Três rodadas por configuração,
com ordem alternada. Valores são medianas em tokens/s.

| Configuração | Prefill | Decode | Faixa do decode |
| --- | ---: | ---: | ---: |
| 4 threads, padrão | 14,90 | 10,82 | 9,96–12,14 |
| 4 threads, P-cores físicos | 29,62 | 16,64 | 16,35–16,81 |
| 6 threads, padrão | 13,97 | 8,66 | 8,41–9,71 |
| 6 threads, P-cores físicos | 37,08 | 17,39 | 16,66–18,73 |
| 10 threads, padrão | 15,54 | 9,09 | 8,29–9,36 |

O Windows informou seis núcleos de maior classe de eficiência e quatro
de menor classe. Nesta máquina, os índices lógicos 0, 2, 4, 6, 8 e 10
representam um thread por P-core. As máscaras `0x55` e `0x555` limitam
o processo e seus filhos a quatro e seis desses threads, respectivamente.
As máscaras são específicas desta topologia.

O teste não isolou processos de fundo nem fixou frequência. A carga e o
Turbo podem afetar os resultados. É necessário repetir com mais modelos,
rodadas e telemetria por núcleo antes de adotar afinidade automática.

O detector de recursos do Rust confirmou AVX2, FMA, F16C e AVX-VNNI.
O experimento AVX-VNNI é descrito abaixo.

## Experimento AVX-VNNI

Foi implementado um caminho experimental para o produto individual
Q6_K × Q8_K. O despacho verifica a CPU e permite ativação com
`LOBSTER_CPU_VNNI=1`. O caminho agrupado de quatro tokens e Q4_K mantêm AVX2.

No mesmo i5-13400F, um microbenchmark release de uma linha de 4096 valores,
100.000 produtos por rodada e sete rodadas alternadas mediu medianas de
37 ms para AVX2 e 48 ms para AVX-VNNI. O experimento fica desativado por
padrão. A medição cobre o kernel, sem representar o desempenho de um modelo
completo.

```powershell
cargo test --release -p lobster-core-cpu --lib medir_vnni_contra_avx2 -- --ignored --nocapture
```

Na raiz do workspace, com o modelo local e PowerShell no Windows

```powershell
cargo build --release -p lobster-cli
.\scripts\bench-cpu-affinity.ps1 -Model "E:\tinyllama-1.1b-chat-v1.0.Q8_0.gguf" -Rounds 3
```

Os resultados individuais são gravados em `target/bench-affinity.json`.
