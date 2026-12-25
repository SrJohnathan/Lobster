# LLaVA 1.5

O caminho visual aceita um modelo de linguagem compatível com o Lobster e seu
**mmproj GGUF correspondente**, com encoder CLIP e projetor `mlp`. TinyLlama
textual isolado não oferece visão. Os pesos do mmproj devem ser F16 ou F32.

## CLI

```powershell
$prompt = "USER: <image>`nDescreva a imagem.`nASSISTANT:"
cargo run --release -p lobster-cli -- generate modelo-llava.gguf --mmproj mmproj.gguf --image foto.png --prompt $prompt --context 1024
```

Use o template de conversa do modelo de linguagem. O marcador literal
`<image>` aparece uma vez e é substituído pelos embeddings. JPEG e PNG locais
são decodificados em Rust. O contexto deve comportar os tokens de texto, os
patches da imagem e a geração.

## API

Carregue `LlavaVision::open`, processe o texto anterior com `Runtime::forward`,
insira a imagem com `Runtime::forward_image` e processe o texto posterior.
`Runtime::generate_prefilled` continua a geração da sessão. Também há entrada
RGB e embeddings explícitos nas camadas de visão e modelos.

## Limites

- CLIP com patches fixos, token CLS e projetor MLP de duas camadas.
- LLaVA-NeXT/UHD, múltiplos recortes, áudio e vídeo ficam fora desta versão.
- A atenção visual usa uma implementação CPU de referência. O desempenho ainda
  não foi medido com um par real de modelos.
- A validação automatizada usa um mmproj sintético e testa o caminho de
  embeddings no modelo de linguagem. A paridade numérica com `mtmd` em um
  LLaVA real permanece pendente.
