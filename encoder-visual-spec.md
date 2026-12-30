# Spec — Encoder visual (mmproj) rápido e exposição no servidor

Status: rascunho aprovado pelo usuário nas respostas da entrevista (29/12/2026).
Escopo: otimização do encoder visual (Gemma 4 agora; Qwen4 no futuro) e suporte a
imagem no `lobster-server`. Não altera o motor de texto.

## 1. Problema

O caminho multimodal já existe no CLI (`generate --mmproj --image`) e na API
Rust (`Gemma4Vision`, `LlavaVision`, `Runtime::forward_gemma4_image`), mas é
muito lento. Medição de base (29/12/2026, `vendor/irom man.png`,
`E:\mmproj-F16-gemma.gguf`, `--max 1 --context 1024`, inclui ~1,5 s de carga):

| Backend | Tempo total |
|---|---|
| Vulkan | ~120 s |
| CPU | ~105 s |

Causas prováveis no código atual (`crates/lobster-llm-vision`):

1. **Pesos F16 convertidos para F32 e reenviados a cada chamada.** O encoder
   chama `backend.mat_mul` por camada (q, k, v, out, gate, up, down, patch e
   projeção). No Vulkan, `dense_to_f32_bytes` converte F16→F32 no host e
   `resolve_weight`/uploads repetem isso a cada chamada; o mmproj F16 tem
   ~985 MB (≈2 GB em F32).
2. **Atenção visual, RMSNorm, RoPE 2D, GELU e pooling rodam em Rust escalar no
   host, single-thread** (`gemma4/math.rs`). A atenção é bidirecional completa:
   O(patch² × cabeças × dim), com grid de até ~280 tokens mergeados.
3. **Cópias de tensores**: `normalize` clona, `add`/`gated_gelu`/`attention`
   alocam novos tensores F32 a cada passo.
4. **Servidor sem multimodal**: não há `--mmproj`, nem `content` multimodal em
   `/v1/chat/completions`, nem flag de backend do encoder.

## 2. Objetivo e não-objetivos

**Objetivo:** reduzir de forma grande o tempo por imagem ("bem melhor que hoje",
sem meta fixa — a meta numérica vem da medição) e permitir testar o Gemini 4
multimodal pelo servidor. Seguir a medição: se o perfil apontar outro gargalo
maior, priorizar o gargalo medido.

**Não-objetivos:**
- Sem plano de visão novo nem pesos residentes na VRAM (usuário: "não, sem
  VRAM extra"; depois: "economizar o máximo de VRAM possível, se tiver coisas
  que não seja trivial, que consome RAM, retire").
- Sem conversão de pesos para outro layout/formato persistente.
- Sem cache persistente de pesos do encoder na VRAM nem cache de cópias F32
  dos pesos em RAM.
- LLaVA 1.5 continua funcionando, mas sua otimização não é obrigatória nesta
  entrega.
- Fora de escopo: áudio, vídeo, múltiplos recortes, URL http de imagem.
- Não quebrar o plano residente do Gemma 4 nem o backend CPU de texto.

## 3. Decisões do usuário

| Tema | Decisão |
|---|---|
| Meta de tempo | "Só ficar bem melhor que hoje"; sem alvo fixo, reportar antes/depois medido |
| O que otimizar | "Faça o que você achar melhor"; seguir o perfil medido |
| VRAM extra | Não; nada de manter o mmproj residente na VRAM |
| Pesos na GPU | Ler **F16 nativo** nos shaders (subir F16 cru e decodificar no shader); manter o caminho F32 quando o mmproj for F32 |
| Host | Paralelizar atenção, normas, RoPE, GELU e pooling com threads; **seguir `--threads`** (nova flag opcional só se fizer falta) |
| Roteamento | Backend CPU → encoder no CPU; backend GPU → encoder na GPU |
| Flag manual | Algo como `--vision-backend cpu\|gpu` no servidor, se possível; sobrescreve o backend do encoder |
| Fallback | Se o encoder no backend escolhido falhar/indisponível, rodar no CPU com aviso no log (não é erro) |
| Escopo por modelo | Por modelo: Gemma 4 agora, Qwen4 no futuro |
| Servidor | Incluído nesta entrega: `--mmproj`, mensagens multimodais, `--vision-backend` |
| Validação | Script de régua reproduzível com a imagem do vendor, antes/depois e descrição gerada |
| VRAM | Economizar o máximo possível; nada de espaço permanente novo; remover o que gasta RAM/VRAM sem ser essencial (instrução do usuário em 29/12/2026) |

## 4. Requisitos funcionais

### 4.1 Backend Vulkan — pesos F16 nativos
- Produtos matriciais do encoder (pesos densos F16) devem ler F16 direto no
  shader, sem conversão para F32 no host por chamada. Novos shaders/ops no
  `lobster-core-vulkan` (ex.: `mat_mul_dense_f16`/multi), selecionados pelo
  dtype do peso. Pesos F32 continuam no caminho atual.
- Saída continua F32; entrada continua F32.
- Paridade com o CPU na tolerância de F16 (medir e registrar).

### 4.1.1 Orçamento de VRAM e RAM (regra do usuário)
- **Pico de VRAM do encoder:** apenas o buffer transitório do peso em uso
  (F16 cru, maior tensor dezenas de MB) + entrada/saída; liberar logo após o
  `mat_mul`. Nada de manter o mmproj inteiro na VRAM.
- **Não usar o cache LRU de pesos do backend (`weight_cache`) para o encoder.**
  Hoje cada peso do encoder entra no cache como F32 (≈2 GB no total) com
  orçamento de 1 GiB, o que despeja pesos do modelo de texto ("evictions") e
  ocupa VRAM ao lado do Gemma. O encoder deve ter caminho próprio sem cache
  persistente; `preload_weights` do modelo não inclui o mmproj.
- **RAM no host:** manter só a cópia F16 do mmproj necessária (≈985 MB) e,
  se barato, ler os pesos direto do mmap sem cópia (avaliar na medição; se não
  for trivial, manter a F16 e remover o resto). Eliminar alocações F32
  temporárias dos pesos (`dense_to_f32_bytes` por chamada), clones de tensores
  (`normalize`, `add`, `gated_gelu`, `attention`) e buffers duplicados
  (patches/entrada/pooling) — reutilizar buffers por etapa.
- **Regra geral:** o que consome RAM/VRAM sem ganho claro na medição sai. A
  régua deve reportar, além do tempo, o pico de VRAM (alocações do backend) e
  o pico de RAM do processo, antes e depois.

### 4.2 Host paralelo
- `gemma4::math` (atenção, normalize, prepare_qkv, gated_gelu, pool, add):
  dividir por cabeças/tokens/linhas usando as threads configuradas
  (`--threads`), com implementação única reutilizável (pool de threads do
  projeto se houver API pública).
- Reduzir cópias: operar no lugar quando possível; fundir `normalize`+`add`
  e `gate/up` quando não mudar valores além da tolerância.
- Mantém-se o caminho single-thread como referência de teste.

### 4.3 Seleção de backend do encoder
- O encoder usa o mesmo backend do runtime quando o backend é CPU (CPU) ou
  GPU (Vulkan). Sem `--vision-backend`, segue o `--backend`.
- `--vision-backend cpu|gpu` no `lobster-server` (e equivalente no CLI se
  barato) para forçar manualmente. Valores inválidos → erro de argumento.
- GPU indisponível, erro de inicialização de shader ou dispositivo sem suporte
  → encoder no CPU e aviso no log do servidor (uma linha, sem derrubar o
  servidor nem a requisição).

### 4.4 Servidor multimodal
- Nova opção `lobster-server <gguf> --mmproj <arquivo> [--vision-backend cpu|gpu]`.
  Detectar o projeto: `clip.vision.projector_type == "gemma4v"` → `Gemma4Vision`;
  caso contrário, `LlavaVision`. Sem `--mmproj`, comportamento atual (texto).
- Em `POST /v1/chat/completions`, aceitar `content` como lista de partes:
  - `{"type":"text","text":"..."}`;
  - `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`
    (PNG/JPEG por data URL; base64 implementado em Rust puro).
  - Uma imagem por mensagem/pedido (o limite do CLI/runtime atual). Mais de uma
    → erro de requisição claro; URL http → erro claro.
- Montar o prompt com o template do modelo (Gemma 4: `<|turn>user\n<image>...<turn|>\n<|turn>model\n`),
  tokenizar antes/depois do marcador, processar texto antes → imagem →
  texto depois, e gerar. Reaproveitar a lógica de `generate_vision.rs`,
  movendo a parte comum para o runtime (CLI e servidor usam a mesma).
- Validar o contexto: tokens de imagem (`image_tokens`) + texto + geração ≤
  capacidade; erro 400 claro citando o tamanho necessário.
- Streaming (`stream:true`) segue funcionando com imagem.
- Requisições sem imagem/sem `--mmproj` não mudam.

### 4.5 Escopo por modelo
- O código do encoder separa o caminho específico Gemma 4 (`gemma4v`) e deixa
  a porta aberta para Qwen4 no futuro, sem criar esqueleto vazio. Não inventar
  suporte a Qwen4 multimídia agora.

## 5. Requisitos não funcionais (AGENTS.md)
- Rust puro; sem C/C++; sem wrapper do llama.cpp.
- Respeitar fronteiras: `lobster-llm-vision` continua sem escolher backend;
  escolha no runtime/servidor. Core não conhece Gemma.
- Arquivos `.rs` novos/alterados significativamente: ~300 linhas, dividir em
  módulos coesos.
- `///` em toda função pública; comentários de invariantes em shaders/unsafe.
- Erros controlados para imagem inválida, base64 inválido, mmproj incompatível,
  contexto insuficiente, backend falho.
- `cargo fmt --check`, `clippy -D warnings`, `cargo test --release --workspace`.

## 6. Medição e testes

### Régua
- Script `scripts/bench-vision-gemma4.ps1` (ou `.sh`): imagem fixa
  `vendor/irom man.png`, mmproj `E:\mmproj-F16-gemma.gguf`, modelo
  `E:\gemma-4-E2B-it-Q4_K_M.gguf`, `--max 1 --context 1024`, backend
  `vulkan` e `cpu`, 3–5 rodadas, mediana/faixa do tempo por imagem, e a
  descrição gerada em cada rodada (deve continuar coerente, ex.: descreve uma
  pessoa sentada em ambiente interno).
- Registrar antes/depois no doc (`docs/gemma4.md` e/ou `docs/vulkan-aprimoramento.md`).

### Testes automatizados
- Vulkan: produto F16 nativo (shader novo) contra referência F32/CPU, com
  formas pequenas, cauda de lote e matriz de 1 linha/coluna; tolerância de F16.
- Visão: atenção/normas/RoPE paralelos contra a implementação escalar com
  tolerância explícita; determinismo.
- Runtime: `--vision-backend` inválido, fallback CPU com aviso quando a GPU não
  está disponível.
- Servidor: parse de `content` multimodal (data URL PNG/JPEG, base64 inválido,
  mais de uma imagem, http), erro de contexto; teste opt-in com o mmproj real
  gerando uma descrição (ou pelo menos HTTP 200 e tokens > 0).
- Testes opt-in seguem o padrão existente (`--ignored`, caminho por env).

## 7. Plano de implementação (ordem)
1. **Perfil**: instrumentar/medir onde o tempo do encode pasa (conversão/upload
   vs mat_mul vs math do host) para confirmar as causas.
2. **Host paralelo e menos cópias** em `gemma4/math.rs` (ganho imediato no CPU
   e no Vulkan, baixo risco).
3. **Produto F16 nativo no Vulkan** (shaders + dispatch + teste de paridade) e
   integrar no encoder.
4. **Seleção de backend do encoder**: runtime + `--vision-backend` no servidor,
   fallback CPU com aviso.
5. **Servidor multimodal**: `--mmproj`, `content` com data URL, reuso da lógica
   de `generate_vision.rs` no runtime, validação de contexto, streaming.
6. **Régua + docs + testes finais**.

## 8. Critérios de aceite
- Tempo por imagem da régua (Vmproj F16, `vendor/irom man.png`) muito menor
  que a base (~120 s Vulkan / ~105 s CPU), com ganho medido e reproduzível;
  relatar o antes/depois no doc.
- A descrição gerada para a imagem continua coerente (mesmo sentido da atual).
- Projeto F16 nativo e math paralelo passam testes de paridade com tolerância
  explícita.
- `lobster-server --mmproj ... --vision-backend gpu` atende uma requisição
  `/v1/chat/completions` com imagem data URL (PNG e JPEG) e responde em
  streaming e não-streaming.
- `--vision-backend cpu` força CPU; GPU falha → CPU com aviso.
- Sem VRAM extra reservada além do que o backend já usa hoje; o encoder não
  deixa pesos no cache LRU nem provoca despejo (`evictions`) dos pesos do
  modelo de texto; pico de VRAM do encoder = buffer transitório do maior peso
  F16 (reportado na régua junto com o pico de RAM do host).
- `fmt --check`, `clippy -D warnings`, `cargo test --release --workspace` verdes;
  testes opt-in executados e reportados.

## 9. Riscos e pendências conhecidos
- O encoder visual LLaVA usa a mesma `math` parcialmente; otimizações não podem
  regredir LLaVA.
- Enviar F16 cru do mmproj a cada chamada custa ~985 MB de PCIe por imagem
  (~0,1–0,2 s em PCIe 4.0). Se a medição mostrar que esse é o gargalo
  dominante, a saída não é cachear na VRAM (regra do usuário): avaliar
  agrupar os uploads por camada (um `vkCmdCopy` por lote, em buffer
  transitório de poucos MB) ou transferir em paralelo, sempre liberando o
  espaço depois.
- Observação durante os testes (29/12/2026): com o prompt
  `...<image>Responda em português. O que aparece na imagem?...`, o modelo
  respondeu "nenhuma imagem fornecida", enquanto a mesma estrutura com pergunta
  curta descreveu a imagem. Investigar se é sensibilidade do modelo/prompt ou
  defeito na inserção dos embeddings; incluir um caso de teste de fumaça com
  pergunta em português.
- O encoder visual não tem hoje medição por etapa; a instrumentação temporária
  do passo 1 pode virar `--profile` se for barata, mas não é requisito.
