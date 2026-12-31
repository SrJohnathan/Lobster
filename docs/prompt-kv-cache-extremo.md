# Tarefa: KV cache extremo no Lobster

## Objetivo
Reduzir ao máximo a memória de contexto, até 1M de tokens, com perda medida contra F32. Modelos: Qwen4-35B-A3B, Gemma 4 e Qwen3.8-27B. Rust puro, sem dependências C/C++.

## Regras
- `lobster-core-*` não depende de `lobster-llm-*`, e o código de modelos não escolhe backend concreto.
- Comece lendo o código (`lobster-llm-models/src/kv_cache.rs`, `qwen4/`, `gemma4/`, `lobster-core-quant`). Não reimplemente o que existe e confira nele as formas dos tensores.
- Trabalhe uma etapa por vez. Ao fim de cada uma, mostre testes e medições e **pare para eu aprovar**.
- Não declare ganho sem medir. O que não puder medir, diga.
- Escopo: CPU. VRAM e Vulkan ficam para depois.

## Etapa 0: inventário e régua
- Liste por modelo e camada o que já é guardado, em qual formato e quantos bytes por token (inclua as chaves do indexador). Verifique quais camadas já não têm KV (DeltaNet), janela deslizante, `V = K` e camadas compartilhadas.
- Crie a medição contra F32: top-1, top-4, margem de logits, perplexidade, `decode_tok_s`, pico de memória e um teste "agulha no palheiro" com tamanho e posições fixos.

## Etapa 1: corrigir a leitura quantizada
No Qwen4, `QsaCache::keys()`/`values()` desquantizam a capacidade inteira a cada leitura. Desquantize só as posições usadas.
**Aceite:** mesma saída de antes; custo de leitura independente de `--context`.

## Etapa 2: arena paginada
Páginas de 64 tokens, alinhadas a 64 bytes, alocadas sob demanda, com os formatos atuais (F32, Q8_0, Q4_0). No Qwen4, o indexador do QSA escolhe as páginas; não crie um segundo índice para ele.
**Aceite:** mesma saída da etapa 1; memória cresce com os tokens usados, não com a capacidade.

## Etapa 3: compressão sem calibração (Hadamard)
FWHT com kernel AVX2 e versão escalar. Keys em 3 bits e Values em 2 bits, com quantização assimétrica. Comprima também as chaves do indexador.
Faça a atenção no espaço transformado: transforme a query uma vez e destransforme só a saída.
**Aceite:** tabela comparando F32, Q8_0, Q4_0 e Hadamard. Proponha os limites de perda antes de rodar.

## Etapa 4: AATC
Base: "KV Cache Compression Through the Lens of Transform Coding" (arXiv 2608.14191). Leia o artigo antes.
- Ferramenta de calibração que gera o `.aatc` (matrizes por camada, bits por canal), com formato versionado e hash do modelo. Separe os dados de calibração dos de teste.
- A calibração é o subcomando `lobster calibrate` (`lobster calibrate modelo.gguf --dataset textos.txt --output modelo.aatc`); não crie um binário novo. O CLI só recebe os argumentos e mostra o relatório.
- Divisão: formato dos blocos e empacotamento em `lobster-core-quant`; coleta de K e V em `lobster-llm-models`; leitura e validação do `.aatc`, covariância, matriz `W` e alocação de bits em `lobster-llm-runtime` (módulo `calibrate`). Só separe num crate de biblioteca `lobster-llm-calibrate` se o módulo crescer muito ou trouxer dependências pesadas, e proponha isso antes.
- Kernels de projeção, empacotamento e leitura.
- Meça o custo por token; matriz densa pode ficar cara no CPU.
**Aceite:** curva de perda por bits (1,5; 2; 2,75; 4) contra Hadamard. Só vira padrão se ganhar.

## Etapa 5: esparsidade e particularidades
- Gemma 4: anel nas camadas locais, `V = K` e camadas compartilhadas sem duplicar buffers (só o que faltar).
- Qwen3.8 e Gemma 4: índice por página (mín./máx.) estilo Quest, com sinks e janela recente. Meça o recall; não suponha que passa de 99%.

## Etapa 6: CLI e servidor
`--cache-type-k/v` com `hadamard-q3`, `hadamard-q2` e `aatc`; `--kv-profile`; `--kv-sparse-budget` (padrão 2048). Perfil incompatível deve dar erro claro.

## Metas de memória (Qwen4, 1M, KV + indexador, na RAM)
Referência em F32: cerca de 46 GiB.
- Obrigatória: até 8 GiB.
- Ambiciosa: até 4 GiB, só se a perda continuar dentro dos limites.

PLE e pesos ficam fora dessa conta. A validação de 1M precisa de tokens escritos de verdade (cache preenchido sinteticamente vale para memória, não para qualidade).
