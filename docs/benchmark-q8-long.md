# Benchmark Q8_0 em CPU (histórico, antes das correções)

> Este documento registra as medições de 25/12/2026 antes das correções de
> atenção/SwiGLU, repack 8×8 com GEMM de 4 tokens e pool. Para o estado atual
> e o diagnóstico completo, consulte [q8-llama-gap.md](q8-llama-gap.md).

## Condições

TinyLlama 1.1B Chat Q8_0, Windows, Intel i5-13400F (10 núcleos,
16 processadores lógicos), plano de energia Equilibrado. Rust 1.99.1,
release. Referência llama.cpp 0fd7adf, CPU, sem GPU. Seis threads, sem
fixação de afinidade, prompt 32, geração 128. Lobster com contexto 256,
pool dinâmico e spin de 0 µs. A máscara herdada do processo de medição
era 0xFFFF.

O Lobster faz geração greedy com IDs de prompt determinísticos. O
llama-bench usa tokens sintéticos e profundidade 32, KV F32 e flash
attention desligado. As taxas medem decode em condições próximas,
com diferenças de entradas e de implementação. Não representam uma
comparação de logits ou de sequências idênticas. Cada execução inicia
um processo novo. O llama-bench foi executado sem warmup.

## Dez rodadas intercaladas

| Motor | Mediana tok/s | Mínimo | Máximo |
| --- | ---: | ---: | ---: |
| Lobster, F32 anterior | 10,925 | 5,11 | 12,87 |
| llama.cpp | 21,392 | 20,138 | 21,697 |

O llama.cpp teve cerca de 1,96× a mediana do Lobster nesta janela.
Os dados de cada rodada e amostras WMI antes/depois estão em
`target/q8-long/current-128.json`. A frequência WMI é uma indicação
limitada, sem rastreamento de clock efetivo por núcleo durante a execução.

## Investigação da variação

O commit 89a0844 foi compilado em worktree separado com o mesmo
compilador e perfil release. A comparação intercalada com o código atual
no caminho F32 anterior produziu as medianas abaixo.

| Geração | Build anterior | Build atual |
| --- | ---: | ---: |
| 16, cinco pares | 12,52 | 12,32 |
| 128, três pares | 11,02 | 11,18 |

As amostras são pequenas e a dispersão é grande. Não foi observado
ganho sistemático entre os builds. Uma segunda experiência manteve
o mesmo executável, modelo e configuração, variando apenas o spin.
Em 0 µs, as três taxas foram 9,88, 11,02 e 22,74 tok/s. Em 100 µs,
foram 10,34, 10,81 e 22,58 tok/s. Em 1000 µs, foram 6,10, 5,80 e
11,64 tok/s. O tempo de CPU do processo dividido pelo tempo de parede
na experiência de 0 µs variou de 2,42 a 4,97.

A oscilação de aproximadamente 11 para 23 tok/s apareceu sem recompilar
nem mudar o código. Os dados são compatíveis com diferenças de
disponibilidade de CPU e escalonamento. A causa exata da medição
histórica permanece indeterminada, pois não há rastreamento contínuo
de frequência, núcleos e carga daquele momento. A telemetria WMI nas
extremidades não permite separar esses fatores. Os tempos incluem o
processo inteiro, enquanto tok/s mede apenas decode.

Dados locais em `target/q8-long/builds.json` e
`target/q8-long/spin-diagnostic.json`. Consulte também
[q8-0-integer.md](q8-0-integer.md) para o repack e seus resultados.

## Reprodução

Compile o Lobster com `cargo build --release -p lobster-cli`. Informe
os caminhos locais do modelo e do llama-bench já compilado.

```powershell
.\scripts\bench-q8-long.ps1 -Model caminho.gguf -Lobster .\target\release\lobster.exe -LlamaBench caminho\llama-bench.exe -Rounds 10 -Generation 128 -Label current-128
.\scripts\bench-q8-spin-diagnostic.ps1 -Model caminho.gguf -Lobster .\target\release\lobster.exe -Rounds 3 -Generation 128
.\scripts\bench-q8-repack.ps1 -Model caminho.gguf -Lobster .\target\release\lobster.exe -Rounds 5
```

Os scripts gravam os resultados em `target/q8-long/`. As medições
podem variar conforme as condições da máquina.
