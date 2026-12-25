# Gemma 4 E2B

O caminho inicial cobre o Gemma 4 denso E2B em CPU, com pesos GGUF Q4_K_M.
O forward usa atenção causal local/global, KV compartilhado, RMSNorm por cabeça,
GELU, embeddings por camada e softcap dos logits. A tabela PLE Q5_K é consultada
diretamente no arquivo mapeado.

## Texto

```powershell
cargo run --release -p lobster-cli -- generate E:\gemma-4-E2B-it-Q4_K_M.gguf --prompt "The capital of France is" --temp 0 --max 12 --context 64 --threads 4
cargo run --release -p lobster-cli -- chat E:\gemma-4-E2B-it-Q4_K_M.gguf --message "Olá" --context 128 --threads 4
```

## Imagem

```powershell
$prompt = "<|turn>user`n<image>What color is the image?<turn|>`n<|turn>model`n"
cargo run --release -p lobster-cli -- generate E:\gemma-4-E2B-it-Q4_K_M.gguf --prompt $prompt --mmproj E:\mmproj-F16-gemma.gguf --image foto.png --temp 0 --max 16 --context 512 --threads 4
```

O marcador `<image>` é substituído pelo encoder visual e pelos delimitadores
nativos do Gemma. JPEG e PNG são aceitos. O redimensionamento usa grade alinhada
ao pooling 3×3 e orçamento visual de até 280 tokens. A capacidade do contexto
deve incluir os tokens visuais e a geração.

## Validação e limites

O E2B Q4_K_M foi carregado com o mmproj F16 local. O prompt textual
`The capital of France is` produziu ` Paris.` no Lobster e no llama.cpp
`0fd7adf`. Uma imagem PNG vermelha gerou `The image is **red**.` no Lobster.
O executável multimodal de referência encerrou com erro no Windows após um aviso
de inicialização do áudio, portanto a paridade numérica visual permanece pendente.

O prefill Gemma é sequencial por token. O cache mantém também o histórico das
camadas locais e pode consumir memória significativa em contextos longos.
Áudio Gemma 4, modelos MoE e variantes sem PLE ainda não estão implementados.
A aceleração específica de GPU permanece sem validação. A implementação usa o
perfil visual `gemma4v`.
