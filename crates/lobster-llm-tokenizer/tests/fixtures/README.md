# Fixtures de tokenizer

Arquivos de teste copiados do [llama.cpp](https://github.com/ggml-org/llama.cpp)
(commit `0fd7adf8e96a15903f4d77e452b23c9eddfe1151`), sob licença MIT (ver
`LICENSE-llama.cpp` nesta pasta):

- `llama-spm/ggml-vocab-llama-spm.gguf`: vocabulário SentencePiece pequeno para testes.
- `llama-spm/ggml-vocab-llama-spm.gguf.inp`: textos de entrada (separados por `\n__ggml_vocab_test__\n`).
- `llama-spm/ggml-vocab-llama-spm.gguf.out`: tokens esperados, uma linha por texto, gerados pelo llama.cpp.

Esses vetores permitem verificar a paridade do `lobster-llm-tokenizer` com o
llama.cpp sem depender de modelos grandes no repositório.
