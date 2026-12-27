# AGENTS.md — Lobster

Este arquivo define as regras obrigatórias para agentes de código que trabalham no **Lobster**. Leia-o antes de inspecionar, planejar ou modificar o repositório. As decisões deste documento devem ser respeitadas em todas as tarefas.

## 1. Missão do projeto

Lobster é um projeto próprio em Rust para computação tensorial e inferência de modelos GGUF, com suporte planejado para Windows, Linux e Android.

O projeto é dividido em duas partes independentes:

- **Lobster Core:** computação tensorial, operações, grafos, quantização, alocação e backends.
- **Lobster LLM:** leitura GGUF, tokenizers, arquiteturas de modelos, KV cache, sampling, templates de conversa e APIs de inferência.

O objetivo é implementar o motor em Rust, sem compilar nem ligar código C ou C++ ao projeto. Drivers, APIs do sistema, NDK e bibliotecas de plataforma necessárias para integração continuam permitidos.

O escopo inicial é **inferência**, não treinamento. GGUF é o formato de entrada; não crie um formato próprio de modelos.

## 2. Regras inegociáveis

1. **Rust primeiro:** não introduza C, C++, bindings ou dependências que compilem código C/C++ como parte do motor.
2. **Não transforme o projeto em wrapper:** não use llama.cpp, ggml ou outro runtime externo como motor de execução.
3. **Referência não é dependência:** ggml, llama.cpp, Candle, Frink e OxiLLaMa podem ser estudados para entender formatos, algoritmos e otimizações. Não os adicione como base do Lobster.
4. **Preserve as fronteiras:** Core não depende de LLM; modelos não dependem de backends concretos.
5. **CPU é obrigatória:** toda funcionalidade essencial deve ter caminho CPU funcional. GPU é opcional.
6. **Quantização importa:** kernels de inferência devem consumir blocos quantizados diretamente sempre que possível. Não expanda todos os pesos para F32 como caminho normal.
7. **Meça antes de afirmar:** não declare algo mais rápido, otimizado ou eficiente sem benchmark reproduzível.
8. **Correção antes de otimização:** primeiro implemente uma referência simples e testável; depois adicione SIMD, paralelismo, fusion ou GPU.
9. **Não invente suporte:** não anuncie formatos, operações, modelos, targets ou recursos que ainda não foram implementados e testados.
10. **Mudanças pequenas e verificáveis:** não reescreva módulos não relacionados à tarefa.

## 3. Arquitetura e direção das dependências

### Lobster Core

Crates planejados:

| Crate | Responsabilidade |
|---|---|
| `lobster-core-quant` | Tipos de blocos quantizados, layouts, leitura e dequantização de referência |
| `lobster-core-tensor` | Tipos, shapes, strides, views, operações e representação do grafo |
| `lobster-core-backend` | Contratos de backend, buffers, alocação e execução |
| `lobster-core-cpu` | Backend CPU: kernels escalares, SIMD e pool de threads |
| `lobster-core-wgpu` | Backend GPU: buffers, dispatch e shaders WGSL via WGPU |

### Lobster LLM

Crates planejados:

| Crate | Responsabilidade |
|---|---|
| `lobster-llm-gguf` | Leitura GGUF, validação de metadados e acesso aos tensores via mmap |
| `lobster-llm-tokenizer` | BPE e SentencePiece a partir dos metadados do modelo |
| `lobster-llm-models` | Arquiteturas e construção das operações; Llama primeiro, Qwen depois |
| `lobster-llm-runtime` | Carregamento, seleção de backend, KV cache, sampling, templates, streaming e cancelamento |
| `lobster-cli` | Inspeção de modelos, geração de texto e benchmarks |
| `lobster-server` | API compatível com OpenAI |
| `lobster-ffi` | ABI C e JNI para integração com aplicativos, inclusive Android |

Os nomes e a divisão acima são o destino arquitetural. Se o repositório ainda não tiver todos esses crates, implemente apenas o necessário para a fase atual; não crie esqueletos vazios sem uma necessidade concreta.

### Fronteiras obrigatórias

- `lobster-core-*` não pode depender de `lobster-llm-*`.
- `lobster-core-tensor` não conhece WGPU, Vulkan, DX12, Llama, Qwen, GGUF ou chat templates.
- `lobster-core-backend` define contratos neutros de execução; não implementa kernels específicos de um backend.
- `lobster-core-cpu` implementa os contratos do Core sem depender do runtime LLM.
- `lobster-core-wgpu` é um crate independente. WGPU e WGSL não vazam para os demais crates.
- `lobster-llm-models` descreve e monta operações; não escolhe nem instancia CPU ou GPU.
- `lobster-llm-gguf` pertence à camada LLM/formato de modelo, não ao Core tensorial.
- `lobster-llm-runtime` seleciona e instancia um backend disponível por meio dos contratos do Core.
- CLI, servidor e FFI consomem o runtime; não duplicam lógica de inferência.

Se uma mudança exigir quebrar uma dessas fronteiras, pare e explique a necessidade antes de implementá-la.

## 4. Organização e tamanho dos arquivos Rust

**Referência: aproximadamente 300 linhas por arquivo `.rs` criado pelo agente.** O objetivo é evitar módulos monolíticos e difíceis de manter — não impor um limite a todos os arquivos do repositório.

- Esta orientação se aplica aos arquivos de código Rust (`.rs`) que o agente criar.
- Ao planejar um arquivo que provavelmente ficará maior que 300 linhas, divida a implementação desde o início em módulos auxiliares (`mod`) organizados por responsabilidade.
- Se um arquivo começar a crescer durante a implementação, extraia funções, tipos e responsabilidades coesas para módulos auxiliares, em vez de concentrar tudo em um único arquivo.
- Arquivos de teste Rust criados pelo agente também devem ser organizados para não virarem arquivos monolíticos; se crescerem, separe os testes por área ou comportamento.
- Não comprima código, remova clareza ou crie divisões artificiais apenas para atingir uma contagem exata. Os módulos devem ter responsabilidades coesas.
- A referência de 300 linhas não se aplica a Markdown, documentação, configuração, `Cargo.lock`, shaders WGSL, fixtures, dados de teste, arquivos gerados ou código de terceiros.
- Não faça uma refatoração ampla de arquivos preexistentes apenas por excederem essa referência. Se a tarefa exigir alterar significativamente um arquivo Rust já grande, considere uma extração auxiliar quando isso ajudar a manter a organização e estiver dentro do escopo.

O importante é antecipar a divisão: se a implementação claramente vai crescer, crie os módulos auxiliares antes que um único `.rs` chegue a centenas de linhas difíceis de navegar.

## 5. Regras para funções e comentários

Comentários devem explicar intenção, contratos, invariantes e decisões — não repetir literalmente o código.

- Toda função pública (`pub`) deve ter documentação Rust `///` descrevendo o que faz, entradas relevantes, resultado e erros/panics quando aplicável.
- Toda função privada não trivial deve ter um comentário curto imediatamente antes dela explicando sua responsabilidade e, quando relevante, seus invariantes ou casos especiais.
- Funções pequenas e óbvias podem dispensar comentário privado quando o nome e o corpo explicarem completamente sua intenção.
- Funções `unsafe` exigem comentário `// SAFETY:` justificando cada precondição necessária.
- Código com `mmap`, offsets, alinhamento, casts, aritmética de tamanhos, acesso a buffers, sincronização, atomics, SIMD ou FFI deve documentar as invariantes e os limites de segurança.
- Kernels numéricos devem explicar convenções de layout, dimensões, tipos, tolerâncias relevantes e qualquer suposição sobre alinhamento.
- Comentários devem ser atualizados ou removidos quando ficarem desatualizados.
- Não use comentários para esconder complexidade evitável; extraia funções com nomes claros.

Exemplo de documentação pública:

```rust
/// Computes the matrix-vector product for the supported tensor layout.
///
/// Returns an error when dimensions or element types are incompatible.
pub fn mat_vec(/* ... */) -> Result</* ... */> {
    // ...
}
```

Exemplo de comentário de segurança:

```rust
// SAFETY: the validated offset and length are within the mapped file.
unsafe {
    // ...
}
```

## 6. Testes obrigatórios

**Toda funcionalidade nova ou alterada precisa de testes automatizados proporcionais ao risco.** Não considere uma tarefa concluída apenas porque compila.

### Regras gerais

- Teste comportamento observável, não detalhes internos desnecessários.
- Inclua testes de sucesso, limites e falhas relevantes.
- Para correções de bugs, adicione um teste que reproduza o bug antes ou junto da correção.
- Testes devem ser determinísticos; não dependa de rede, relógio real, GPU específica ou arquivos pessoais.
- Use fixtures pequenas e versionadas quando necessário. Não inclua modelos GGUF grandes no repositório.
- Separe testes unitários e de integração quando isso melhorar o isolamento.
- Testes também devem respeitar o limite de 300 linhas por arquivo.
- Não ignore testes que falham nem enfraqueça assertions só para obter CI verde.
- Se um teste não puder ser executado no ambiente atual, informe isso explicitamente e diga qual validação ficou pendente.

### Testes específicos por área

**GGUF e mmap**
- Arquivo válido, metadados e índices.
- Tipos desconhecidos ou não suportados.
- Offsets, alinhamento, tamanhos e dimensões inválidos.
- Arquivo truncado ou corrompido.
- Garantir erro controlado, sem panic, overflow ou alocação descontrolada.

**Quantização**
- Dequantização de referência por bloco.
- Valores de fronteira e escalas especiais.
- Layout, quantidade de valores e tamanho em bytes.
- Comparação com vetores de referência gerados por uma implementação confiável, respeitando a licença e registrando a origem.

**Tensor e operações**
- Shapes compatíveis e incompatíveis.
- Strides, views, offsets e limites.
- Casos pequenos calculados manualmente.
- Dimensões degeneradas e valores de fronteira.
- Verificação numérica com tolerância explícita.

**Backends**
- Mesmos casos de teste para CPU escalar e kernels otimizados.
- Comparação entre implementações dentro de tolerâncias definidas.
- Erros para operações, tipos ou layouts não suportados.
- Testes WGPU devem poder ser identificados/separados quando o ambiente não tiver adaptador compatível; não finja que foram executados.

**Modelos e runtime**
- Formas e dimensões das operações por arquitetura.
- KV cache: inserção, leitura, posições, limites e tipos.
- Sampling com seed/configuração determinística quando aplicável.
- Tokenizer com casos conhecidos e round-trip quando válido para o vocabulário.
- Streaming, cancelamento e tratamento de erros.

### Testes numéricos

- Não exija igualdade bit a bit entre kernels que usam ordens de soma diferentes.
- Defina tolerâncias absolutas e relativas justificadas.
- Compare primeiro operações pequenas; depois camadas e logits.
- Registre dtype, formato quantizado, backend e tolerância no teste.
- Para caminhos otimizados, mantenha uma implementação de referência simples sempre que viável.

## 7. Qualidade e estilo Rust

- Use Rust estável, salvo decisão explícita e documentada em contrário.
- Prefira tipos fortes e APIs explícitas a flags booleanas ambíguas.
- Evite `unwrap()` e `expect()` em caminhos que processam arquivos, modelos ou entradas externas. Em testes e invariantes comprovadas, podem ser apropriados.
- Não use `panic!` para erros esperados de arquivo, formato, dimensão ou backend.
- Valide tamanhos e offsets antes de alocar ou acessar memória.
- Use `checked_add`, `checked_mul` e conversões verificadas quando houver risco de overflow.
- Evite cópias de tensores e buffers sem justificativa; documente quando a cópia for intencional.
- Não introduza abstrações genéricas sem pelo menos um caso de uso real.
- Prefira dependências pequenas e justificadas. Antes de adicionar uma crate, explique por que a biblioteca padrão ou uma dependência já existente não atende.
- Não adicione dependência que introduza C/C++ no build do motor.
- Preserve compatibilidade entre Windows, Linux e Android; isole código específico de plataforma.
- Use `Result` e tipos de erro claros nas fronteiras entre crates.
- Não silencie erros com `let _ = ...` sem justificativa explícita.

## 8. Desempenho e benchmarks

- Mantenha uma implementação escalar de referência para validar kernels otimizados.
- Só adicione SIMD, multithreading, kernel fusion, prepacking ou cache persistente depois de medir o caminho anterior.
- Faça dispatch de recursos de CPU em runtime; não presuma que toda máquina suporta AVX2, NEON, dotprod ou i8mm.
- Não presuma que GPU é mais rápida. Considere upload, transferência, dispatch, sincronização, memória disponível e suporte do driver.
- O Core deve continuar funcional sem WGPU.
- Separe métricas de prompt processing (prefill) e geração (decode).
- Registre modelo/quantização, hardware, sistema, driver, compilador, flags, threads, contexto, RAM/VRAM, tempo de carga e tokens/s.
- Compare com llama.cpp em condições equivalentes. Não compare números obtidos com configurações diferentes como se fossem equivalentes.
- Não use apenas a máquina mais potente como prova de otimização. Valide também em hardware mais limitado.
- Repita medições e informe variação; uma execução isolada não prova ganho.
- Não coloque benchmarks instáveis como testes obrigatórios de CI sem controle adequado do ambiente.

## 9. Segurança e robustez

Arquivos GGUF e entradas de API devem ser tratados como dados não confiáveis.

- Valide offsets, alinhamento, dimensões, contagens, tipos e tamanhos antes de ler ou alocar.
- Defina limites razoáveis para alocações e estruturas derivadas dos metadados.
- Evite overflow em cálculos de bytes, elementos e índices.
- Trate dados truncados, inválidos ou incompatíveis com erros recuperáveis.
- Não execute conteúdo fornecido pelo modelo ou pelo arquivo.
- Em FFI, valide ponteiros, comprimentos, ownership, lifetime e convenção de chamadas; documente contratos `unsafe`.
- Não exponha detalhes internos ou caminhos locais em mensagens de erro públicas sem necessidade.

## 10. Fluxo de trabalho do agente

Antes de editar:

1. Leia este `AGENTS.md` e o plano atual do Lobster.
2. Inspecione o workspace e os crates existentes; não presuma que o plano já foi implementado.
3. Identifique a fase atual e o critério de pronto relacionado à tarefa.
4. Verifique as APIs, convenções e testes já existentes.
5. Apresente um plano curto quando a tarefa envolver múltiplos arquivos, mudanças arquiteturais ou risco de regressão.

Durante a implementação:

1. Faça a menor mudança coesa que resolva o problema.
2. Respeite a direção das dependências e o limite de linhas.
3. Documente funções e invariantes conforme as regras deste arquivo.
4. Adicione ou atualize testes junto com a implementação.
5. Não altere arquivos ou módulos sem relação com a tarefa.
6. Não marque fases como concluídas sem cumprir seus critérios de pronto.

Antes de finalizar:

1. Execute `cargo fmt --all -- --check`.
2. Execute `cargo clippy --workspace --all-targets --all-features -- -D warnings`, ajustando o comando se o workspace ainda não suportar todas as features/targets.
3. Execute `cargo test --workspace`, ou os testes específicos afetados se o workspace ainda estiver em construção.
4. Execute `cargo check` para os targets relevantes disponíveis no ambiente.
5. Verifique se os arquivos `.rs` criados estão organizados em módulos coesos e evite arquivos Rust monolíticos (referência de aproximadamente 300 linhas).
6. Revise `git diff` para detectar mudanças não relacionadas, comentários obsoletos e testes ausentes.
7. Informe os comandos executados, resultados, limitações do ambiente e testes que ficaram pendentes.

Não afirme que um comando passou se ele não foi executado. Não esconda falhas de compilação ou testes.

**Commits:** não adicione rodapé de atribuição de IA (`🤖 Generated with ...`, `Co-Authored-By: <ferramenta>`) às mensagens de commit. O autor do commit é o desenvolvedor configurado no git.

## 11. Escopo e decisões

- Não implemente várias arquiteturas de modelo ao mesmo tempo. Llama primeiro; Qwen depois que o caminho inicial estiver estável.
- Não implemente GPU antes de existir um caminho CPU correto e mensurável.
- Não implemente treinamento no escopo inicial.
- Não crie formatos próprios de pesos ou conversores desnecessários; GGUF é a entrada inicial.
- Não faça otimizações especulativas sem benchmark.
- Se o plano não definir uma decisão necessária, escolha a alternativa mais simples que preserve as fronteiras e registre a decisão. Para decisões que alterem arquitetura, compatibilidade, licença ou escopo, pergunte antes de prosseguir.
- Não mude nomes de crates, arquitetura ou metas do projeto silenciosamente.

## 12. Definição de concluído

Uma tarefa só está concluída quando:

- A implementação respeita a arquitetura e o escopo.
- Os arquivos Rust criados estão organizados em módulos coesos, sem arquivos monolíticos desnecessários.
- Funções e invariantes relevantes estão documentadas.
- Testes adequados foram adicionados ou atualizados.
- Formatação, lint, testes e checks aplicáveis foram executados.
- Não há regressões conhecidas ocultadas.
- O resumo final informa o que mudou, como validar e o que não pôde ser testado.

**Princípio final:** primeiro correção e arquitetura limpa; depois desempenho medido. O Lobster deve ser um motor Rust independente, não um wrapper disfarçado de outro projeto.
