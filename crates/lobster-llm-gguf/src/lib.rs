//! Leitura de arquivos GGUF: cabeçalho, metadados, índices e acesso aos tensores via mmap.
//!
//! Pertence à camada LLM/formato de modelo, não ao Lobster Core. A implementação
//! inicial prevê validação de limites, alinhamento, tipos e offsets.
