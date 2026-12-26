//! Tipos de blocos quantizados, layouts, leitura e dequantização de referência.
//!
//! Pertence ao Lobster Core e não depende de nenhum outro crate do workspace,
//! nem de componentes da camada LLM. Implementa os formatos do GGUF — Q8_0,
//! Q4_0, Q4_K, Q5_K, Q6_K, IQ4_NL e IQ4_XS — com layout portado de
//! `ggml-common.h` e `ggml-quants.c` do llama.cpp (licença MIT), além de `F16`
//! para escalas.
//!
//! As funções `dequantize_block` decodificam um bloco para um buffer fixo e
//! são usadas pelos kernels de inferência para consumir os bytes quantizados
//! diretamente, sem expandir a matriz inteira para F32. As funções
//! `dequantize_row`/`quantize_row` existem como caminho de referência e para
//! testes; os quantizadores de Q4_K e Q6_K são simplificados (válidos e
//! determinísticos, mas não bit a bit iguais aos do llama.cpp).

mod error;
mod f16;
pub mod iq4_nl;
pub mod iq4_xs;
pub mod q4_0;
pub mod q4_k;
pub mod q5_k;
pub mod q6_k;
pub mod q8_0;

pub use error::QuantError;
pub use f16::F16;
