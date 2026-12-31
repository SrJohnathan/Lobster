# crates/train

Crates de treinamento do Lobster para a arquitetura Maré
(`crates/lobster-mare/docs/plano.md`). Workspace próprio, fora dos membros
do workspace principal por enquanto.

Primeira versão funcional (31/12/2026): tensor f32 denso, autograd por
tape verificado por diferenças finitas, modelo Maré (delta com portão,
memória de páginas por IDs, MoE SwiGLU top-2) e controles C0/C1/C2,
AdamW, BPE byte-level, tarefa sintética E0, perplexidade/agulha e
checkpoint em formato próprio documentado.

```bash
cargo test --release
cargo run --release --bin mare-smoke -- 60 mare /tmp/mare.ckpt
cargo run --release --bin mare1-step -- 3 128
```

Limites honestos desta versão: CPU single-thread, MoE calcula todos os
especialistas e pondera os escolhidos, seleção de páginas por trecho sem
gradiente na escolha, geração recalculando o contexto, sem GGUF ainda.
Serve para provar arquitetura e treinar curto; treino longo pede
paralelismo/GPU e esparsidade real de kernel.
