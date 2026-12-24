//! Backend CPU: kernels escalares, SIMD e pool de threads.
//!
//! Nesta fase o crate oferece apenas o backend escalar de referência
//! ([`CpuBackend`]), que implementa o contrato [`Backend`] do
//! `lobster-core-backend` sem SIMD nem paralelismo. Kernels otimizados e
//! quantizados entram nas fases seguintes, sempre comparados a este caminho.

mod backend;
mod ops;
mod slice;
mod validate;

pub use backend::CpuBackend;
