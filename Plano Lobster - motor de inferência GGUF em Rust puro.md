# Lobster — motor de computação e inferência GGUF em Rust puro

Para Windows, Linux e Android · 24 de dezembro de 2026

## Visão do projeto

**Lobster** é um projeto próprio, escrito em Rust, para executar modelos de linguagem a partir de arquivos GGUF, sem compilar nem ligar código C ou C++ ao projeto.

A arquitetura será dividida em duas partes independentes:

1. **Lobster Core:** biblioteca de computação tensorial e execução. Conhece tensores, operações, grafos, quantização e backends, mas não conhece modelos de linguagem, tokenização ou chat templates.
2. **Lobster LLM:** camada de inferência que utiliza o Core. Conhece GGUF como formato de modelo, tokenizers, arquiteturas como Llama e Qwen, KV cache, sampling e protocolos de conversa.

Os backends também serão crates separados. Em particular, `lobster-core-wgpu` implementa execução GPU usando WGPU/WGSL e não depende da camada LLM. A separação segue a ideia de manter a biblioteca de computação independente do motor de inferência, como ocorre na divisão entre ggml e llama.cpp.

“Rust puro” significa que nenhum código C ou C++ será compilado nem ligado ao projeto. Drivers de GPU, APIs do sistema e ferramentas necessárias ao target Android continuam podendo ser utilizados.

## Princípios arquiteturais

- GGUF é o formato de entrada inicial; não criar um formato próprio de modelos.
- O Core não conhece Llama, Qwen, tokenizer, chat template ou API OpenAI.
- Os modelos descrevem e montam operações; não escolhem CPU ou GPU.
- Cada backend implementa os contratos definidos pelo Core.
- CPU funciona sozinha e é o caminho de referência funcional.
- GPU é opcional e só será selecionada quando suportar as operações e compensar o custo de execução e transferência.
- Quantização deve ser consumida diretamente pelos kernels sempre que possível, sem expandir todos os pesos para F32.
- Priorizar inferência; treinamento não faz parte do escopo inicial.

## O que já existe

Não foi identificado, numa busca rápida, um port 1:1 do ggml em Rust puro. Os crates `ggml` e `rust-ggml` são bindings para a biblioteca em C. Há, porém, motores que implementaram seus próprios kernels.

| Projeto | O que é | Uso para o Lobster |
| --- | --- | --- |
| [Candle](https://github.com/huggingface/candle) | Framework de ML da Hugging Face; lê GGUF | Referência de API, tensores e suporte a modelos |
| [Fork FerrisMind/candle](https://github.com/FerrisMind/candle) | Candle com Vulkan e WGPU, inclusive Android | Referência experimental para GPU; depende de um fork |
| [Frink](https://www.fratepietro.com/2026/frink-rust-alternative-to-llama-cpp/) | Motor GGUF em Rust, em crates; CPU, Metal e CUDA | Estudar kernels e divisão de responsabilidades |
| [OxiLLaMa](https://docs.rs/oxillama) | Motor em crates, com backend WGPU opcional | Estudar arquitetura e integração com WGPU |

Nenhum desses projetos será a base do Lobster. Os números do Frink são do próprio autor e, em parte, de versões antigas. Do OxiLLaMa não foi encontrado benchmark medido, apenas a meta. Nenhum foi testado neste projeto.

## Workspace e crates

Workspace Cargo. Prefixos `lobster-core-*` para a biblioteca de computação e `lobster-llm-*` para a camada de inferência.

### Lobster Core

| Crate | Responsabilidade | Depende de |
| --- | --- | --- |
| `lobster-core-quant` | Tipos de bloco quantizado, layouts, leitura e dequantização de referência | nenhum |
| `lobster-core-tensor` | Tipos, shapes, strides, views, operações e representação do grafo | `lobster-core-quant` |
| `lobster-core-backend` | Contratos de backend, buffers, alocação e execução de operações/grafos | `lobster-core-tensor` |
| `lobster-core-cpu` | Backend CPU: kernels escalares, SIMD e pool de threads | `lobster-core-backend`, `lobster-core-quant` |
| `lobster-core-wgpu` | Backend GPU: buffers, dispatch e shaders WGSL via WGPU | `lobster-core-backend`, `lobster-core-quant` |

O Core deve permanecer utilizável sem o crate `lobster-core-wgpu`. WGPU não será dependência obrigatória nem será conhecido pelos crates de tensor, modelos ou runtime.

### Lobster LLM

| Crate | Responsabilidade | Depende de |
| --- | --- | --- |
| `lobster-llm-gguf` | Leitura GGUF: cabeçalho, metadados, índices e acesso aos tensores via mmap | nenhum |
| `lobster-llm-tokenizer` | BPE e SentencePiece a partir dos metadados do modelo | `lobster-llm-gguf` |
| `lobster-llm-models` | Arquiteturas e construção das operações (Llama primeiro, Qwen depois) | `lobster-llm-gguf`, `lobster-core-tensor` |
| `lobster-llm-runtime` | Carregamento, seleção de backend, KV cache, sampling, chat templates, streaming e cancelamento | crates do Core e da camada LLM |
| `lobster-cli` | Geração de texto, inspeção de modelos e benchmarks | `lobster-llm-runtime` |
| `lobster-server` | API compatível com OpenAI | `lobster-llm-runtime` |
| `lobster-ffi` | ABI C e JNI para integração com aplicativos Android | `lobster-llm-runtime` |

`lobster-llm-gguf` é um leitor de formato de modelo; não é parte do Core tensorial. O Core pode ser usado por outros projetos sem carregar GGUF ou qualquer componente de inferência.

### Direção das dependências

```text
                    lobster-cli / lobster-server / lobster-ffi
                                      |
                              lobster-llm-runtime
                               /            \
                    lobster-llm-models   lobster-llm-tokenizer
                            |                    |
                     lobster-core-tensor   lobster-llm-gguf
                            |
                    lobster-core-backend
                       /          \
          lobster-core-cpu      lobster-core-wgpu
                       \          /
                    lobster-core-quant
```

O diagrama é conceitual: os crates de backend implementam os contratos do Core; o runtime escolhe e instancia o backend disponível. `lobster-llm-models` não conhece implementações concretas de CPU ou WGPU.

## Estudo do ggml e do llama.cpp

O ggml tem licença MIT: qualquer trecho de código portado precisa manter os avisos de copyright e cumprir os termos da licença. Os caminhos abaixo podem mudar; conferir no repositório antes de estudar ou portar.

| O que ler | O que aprender | Destino no Lobster |
| --- | --- | --- |
| `gguf.cpp` | Cabeçalho, metadados, alinhamento e índices dos tensores | `lobster-llm-gguf` |
| `ggml-quants.c` | Layout dos blocos e dequantização | `lobster-core-quant` |
| `ggml.c`, `ggml-alloc.c` | Operações, grafo e reutilização de memória | `lobster-core-tensor`, `lobster-core-backend` |
| `ggml-cpu/` | Kernels SIMD, threads e reorganização de pesos | `lobster-core-cpu` |
| `ggml-vulkan/`, `ggml-webgpu/` | Estratégias de kernels e execução GPU | `lobster-core-wgpu` |
| llama.cpp: modelos, vocabulário, KV cache e sampling | O que fica acima da biblioteca de computação | crates `lobster-llm-*` |

Estudar a arquitetura e os algoritmos não significa copiar código automaticamente. Qualquer port literal deve preservar os avisos de licença e ser identificado no histórico do projeto.

## Backend GPU e shaders

A separação entre biblioteca de computação e inferência também vale para GPU: `lobster-core-wgpu` é um backend independente, não um módulo interno do runtime LLM.

| Backend de referência | Linguagem/tecnologia | Observação |
| --- | --- | --- |
| `ggml-vulkan/` | GLSL compilado para SPIR-V | Referência de desempenho e estratégias Vulkan |
| `ggml-webgpu/` | WGSL | Referência inicial mais próxima da linguagem usada pelo WGPU |
| `ggml-opencl/` | OpenCL C | Referência para GPUs móveis, incluindo Adreno |
| `ggml-metal/` | Metal | Ecossistema Apple; fora do backend inicial |
| `ggml-cuda/` | CUDA | Ecossistema NVIDIA; fora do backend inicial |

Começar pelo `ggml-webgpu/` para estudar WGSL e conceitos de dispatch. `ggml-vulkan/` serve como referência adicional, mas seus shaders e extensões não podem ser presumidos compatíveis com WGPU.

O backend WGPU deve lidar com alocação e ciclo de vida dos buffers, dispatch, sincronização, limites de dispositivos e operações suportadas. A camada LLM não deve conter shaders nem lógica específica de GPU.

## Formatos quantizados iniciais

| Formato | Valores por bloco | Bytes por bloco |
| --- | ---: | ---: |
| Q8_0 | 32 | 34 |
| Q4_0 | 32 | 18 |
| Q4_K | 256 | 144 |
| Q6_K | 256 | 210 |

A implementação começa com kernels de referência corretos e testáveis. A dequantização para F32 pode existir como caminho de validação, mas o caminho otimizado deve operar diretamente nos blocos quantizados.

## Desempenho: CPU, memória e GPU

Na geração, cada token precisa consultar grande parte dos pesos do modelo. Em muitos cenários de batch 1, a largura de banda da memória limita o throughput:

```latex
\text{tokens/s máximo} \approx \frac{\text{banda de memória}}{\text{bytes dos pesos lidos por token}}
```

Exemplo teórico: modelo 8B em Q4_K_M com aproximadamente 4,9 GB de pesos e DDR4-3200 em dois canais (51,2 GB/s teóricos) resulta em cerca de 10,4 tokens/s como teto simplificado. O valor real depende da banda medida, cache, overhead, formato efetivo e implementação.

| Gargalo | Técnica | Quando |
| --- | --- | --- |
| Geração limitada por memória | Quantização menor e kernels que leem blocos quantizados diretamente | Fases de quantização e otimização CPU |
| Geração limitada por memória | Decodificação especulativa e modelos MoE | Depois de modelos e runtime estáveis |
| Prompt limitado por cálculo | Matriz por matriz em blocos que cabem no cache | Otimização CPU |
| Prompt limitado por cálculo | Pesos intercalados; VNNI, dotprod e i8mm | Otimização SIMD |
| Threads | Pool persistente; medir diferentes quantidades de threads | Otimização CPU |
| RAM | mmap sem cópia desnecessária; buffers reutilizados | Desde o leitor e executor iniciais |
| KV cache | Tipos de cache quantizados, como Q8 | Depois do caminho F16/F32 correto |
| GPU | Kernel fusion, controle de transferências e reutilização de buffers | Depois do backend funcional |

Reorganizar pesos cria uma cópia. Uma opção é salvar um cache em disco no layout otimizado para determinada CPU e abri-lo com mmap. Esse cache deve ser opcional, validado e regenerável; no Android, sua criação deve considerar espaço em disco, tempo e consumo de energia.

## Estratégia de desenvolvimento

Cada fase só termina quando o critério de pronto passa. Primeiro estabelecer um caminho funcional de ponta a ponta na CPU; depois otimizar; por fim adicionar GPU sem contaminar a arquitetura do Core.

| Fase | Entrega | Critério de pronto |
| --- | --- | --- |
| 0 | Workspace Lobster, crates iniciais e CI | Todos os crates iniciais compilam nos targets definidos |
| 1 | `lobster-llm-gguf`, tokenizer e CLI de inspeção | Metadados/tensores validados; tokens iguais aos do llama.cpp em textos de teste |
| 2 | Core mínimo e CPU escalar F32/F16 | Um Llama pequeno gera logits próximos aos do llama.cpp; comparação por operador/camada |
| 3 | Quantização Q8_0, Q4_0, Q4_K e Q6_K | Resultados numéricos dentro da tolerância definida; saída greedy comparável em prompts curtos |
| 4 | CPU SIMD e multithread | AVX2/NEON comparados ao escalar; benchmark registrado contra llama.cpp |
| 5 | Android ARM64 | CLI ou app mínimo gera texto em aparelho real, com RAM e temperatura medidas |
| 6 | Runtime e servidor | Streaming, cancelamento, API OpenAI-compatible e suporte inicial a Qwen |
| 7 | `lobster-core-wgpu` | Backend executa operações corretas e supera CPU em pelo menos um cenário desktop e um dispositivo móvel testados |

## Tarefas por fase

- **Fase 0:** criar workspace; estabelecer convenções de crates `lobster-core-*` e `lobster-llm-*`; CI para Windows, Linux e Android; formatação, lint e testes.
- **Fase 1:** implementar leitor GGUF com validação de limites, alinhamento, tipos e offsets; rejeitar arquivos corrompidos sem panic ou alocação descontrolada; implementar tokenizer; criar CLI para listar metadados e tensores.
- **Fase 2:** implementar Core tensorial mínimo, backend trait e CPU escalar; operações iniciais: produto matriz-vetor, RMSNorm, RoPE, atenção, SwiGLU e KV cache; comparar valores camada por camada.
- **Fase 3:** implementar Q8_0 primeiro, depois Q4_0, Q4_K e Q6_K; criar vetores de teste e comparação com ggml; evitar expandir pesos inteiros para F32 no caminho de inferência.
- **Fase 4:** implementar AVX2 e NEON com dispatch em runtime; medir contra kernels escalares; depois avaliar blocagem, intercalação, pool persistente e layouts de pesos.
- **Fase 5:** testar em aparelho Android real; medir RAM, tempo de carga, aquecimento, consumo e comportamento de núcleos grandes/pequenos; validar JNI/ABI somente quando a integração exigir.
- **Fase 6:** consolidar runtime, templates, sampling, streaming e cancelamento; adicionar API compatível com OpenAI; implementar Qwen após Llama estar estável.
- **Fase 7:** implementar `lobster-core-wgpu` como crate independente; começar por produto de matrizes; medir transferência, dispatch, sincronização, memória GPU e tempo total; manter CPU como fallback para operações não suportadas.

## Política de benchmarks e validação de hardware

Não declarar o Lobster otimizado com base apenas no PC principal. Uma máquina mais potente pode esconder ineficiências de memória, paralelismo, alocação ou transferência.

- Definir uma máquina de referência com hardware e sistema operacional registrados; usar sempre a mesma configuração nas comparações de regressão.
- Usar máquinas mais limitadas como validação adicional de memória e desempenho, sem misturar seus resultados com os da máquina de referência.
- Manter o PC principal como ambiente de desenvolvimento e como teste de escala, não como única prova de otimização.
- Registrar CPU, GPU, RAM, VRAM, sistema, driver, versão do compilador, flags, modelo GGUF, quantização, contexto e número de threads em cada benchmark.
- Comparar com llama.cpp usando o mesmo GGUF, a mesma máquina, o mesmo número de threads e configurações equivalentes.
- Separar prompt processing (prefill) de geração (decode).
- Registrar tokens/s, tempo de carga, pico de RAM, pico de VRAM e, quando possível, consumo e temperatura.
- Repetir medições e registrar média e variação; não usar uma execução isolada como conclusão.
- Toda otimização precisa mostrar ganho no cenário-alvo sem regressão inaceitável nos demais cenários suportados.

Meta inicial proposta, ainda a confirmar: atingir pelo menos 80% dos tokens/s do llama.cpp em CPU com um modelo Q4_K_M, tanto em geração quanto em processamento de prompt, medidos em condições equivalentes. A meta não substitui limites de memória, estabilidade e correção numérica.

## Build e plataformas

| Sistema | Target | Build |
| --- | --- | --- |
| Windows | `x86_64-pc-windows-msvc` | `cargo build --release` em runner Windows |
| Linux | `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu` | `cargo build`; `cross` para ARM quando necessário |
| Android | `aarch64-linux-android` | `cargo ndk -t arm64-v8a build --release` |

O Android precisa do NDK para a ligação com o sistema e para produzir o artefato Android, mesmo sem código C/C++ próprio no projeto. Detectar recursos da CPU em runtime para que um binário possa selecionar kernels compatíveis. Em ARM, dotprod e i8mm podem exigir `asm!` caso os intrinsics necessários não estejam disponíveis no Rust estável para o target adotado.

## Riscos e limites

- **Desempenho CPU:** alcançar o llama.cpp é difícil; medir desde o primeiro caminho funcional, sem adiar benchmarks para o fim.
- **Escopo do Core:** evitar criar um framework tensorial genérico; priorizar operações necessárias à inferência.
- **Quantização:** formatos têm layouts e requisitos específicos; validar cada implementação com vetores de referência.
- **GPU:** WGPU não garante aceleração; transferência, dispatch e limitações dos drivers podem tornar a execução mais lenta que CPU.
- **Android:** memória limitada, térmica e núcleos heterogêneos exigem testes em aparelho real.
- **Portabilidade:** disponibilidade e desempenho de WGPU variam entre drivers e dispositivos; CPU precisa continuar funcional sozinha.
- **Arquitetura:** impedir dependência do Core em crates LLM e impedir que modelos conheçam backends concretos.

## Primeiros passos

1. Criar o workspace `lobster` com `lobster-core-quant`, `lobster-core-tensor`, `lobster-core-backend`, `lobster-llm-gguf` e `lobster-cli`, além da CI.
2. Implementar o leitor GGUF com mmap e fazer o CLI listar metadados, tensores, tipos, dimensões e offsets de um arquivo real.
3. Implementar Q8_0 escalar e produto matriz-vetor no backend CPU, comparando os resultados com ggml.
4. Fechar o contrato mínimo entre `lobster-core-backend` e `lobster-core-cpu` antes de iniciar o backend WGPU.
5. Medir a banda de memória e estabelecer a primeira baseline de benchmark nas máquinas de referência.
6. Só então expandir para o caminho completo de inferência Llama.
