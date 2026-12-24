//! Backend CPU: kernels escalares, SIMD e pool de threads.
//!
//! Nesta fase o crate oferece apenas o backend escalar de referência
//! ([`CpuBackend`]), que implementa o contrato [`Backend`] do
//! `lobster-core-backend` sem SIMD nem paralelismo. Produto matriz-vetor e
//! embedding aceitam pesos quantizados (Q8_0, Q4_0, Q4_K e Q6_K) e consomem os
//! blocos diretamente, bloco a bloco. Kernels otimizados entram nas fases
//! seguintes, sempre comparados a este caminho.

mod backend;
mod ops;
mod ops_quant;
mod slice;
mod validate;

pub use backend::CpuBackend;
