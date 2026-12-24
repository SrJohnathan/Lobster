//! Backend CPU: kernels escalares, SIMD e pool de threads.
//!
//! O backend escalar ([`CpuBackend`]) é a referência numérica; `mat_vec` de
//! pesos quantizados usa kernels AVX2/FMA em `x86_64` quando disponíveis
//! (detecção em runtime) e distribui linhas em um pool Rayon quando criado com
//! [`CpuBackend::with_threads`]. Em outras arquiteturas o caminho escalar
//! permanece como fallback.

mod backend;
mod ops;
mod ops_quant;
mod ops_quant_embed;
mod q8k;
#[cfg(test)]
mod q8k_ref;
#[cfg(target_arch = "x86_64")]
mod simd_avx2;
mod slice;
mod validate;

pub use backend::CpuBackend;
