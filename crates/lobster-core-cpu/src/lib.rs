//! Backend CPU: kernels escalares, SIMD e pool de threads.
//!
//! O backend escalar ([`CpuBackend`]) é a referência numérica; `mat_vec` e
//! `mat_mul` (prefill em lote) de pesos quantizados usam kernels AVX2/FMA em
//! `x86_64` quando disponíveis (detecção em runtime) e distribuem linhas em um
//! pool Rayon quando criado com [`CpuBackend::with_threads`]. Em outras
//! arquiteturas o caminho escalar permanece como fallback.

mod backend;
mod batch;
mod cpu;
#[cfg(target_arch = "x86_64")]
mod dense_batch;
#[cfg(target_arch = "x86_64")]
mod dense_batch_f16;
#[cfg(target_arch = "x86_64")]
mod dense_batch_f32;
#[cfg(target_arch = "x86_64")]
mod dense_simd;
#[cfg(target_arch = "x86_64")]
mod dense_vec;
mod expert_cache;
mod memory;
mod ops;
mod ops_batch;
mod ops_f32;
mod ops_quant;
mod ops_quant_batch;
mod ops_quant_batch_fill;
mod ops_quant_embed;
mod ops_quant_mat_mul_group;
mod ops_quant_mat_mul_id;
mod ops_quant_mat_mul_id_q8_0;
mod pool;
mod projection_group;
mod q4_k_8x8;
mod q6_k_8x8;
mod q6_k_8x8_cache;
#[cfg(target_arch = "x86_64")]
mod q8_0_int;
mod q8_cache;
mod q8k;
#[cfg(test)]
mod q8k_ref;
mod repack_budget;
mod repack_cache;
mod repacked;
mod shared_ptr;
#[cfg(target_arch = "x86_64")]
mod simd_avx2;
mod slice;
mod validate;

pub use cpu::{CpuBackend, RepackStats};
pub use pool::ThreadPool;
pub use q8_cache::Q8CacheStats;
pub use repack_budget::RepackStatus;
