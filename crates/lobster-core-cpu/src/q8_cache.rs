//! Cache de quantização Q8_K das ativações para reutilização entre Q/K/V.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use lobster_core_tensor::{DType, Tensor};

use crate::ops_quant::{activations, use_q8k_kernel};
use crate::pool::SpinPool;
use crate::q8k::{self, BlockQ8K};
use crate::shared_ptr::SharedPtr;

/// Elementos mínimos para distribuir a quantização entre os workers do pool.
///
/// Abaixo disso o custo de acordar o pool domina a quantização de um lote
/// pequeno; em 64×1536 (98 mil elementos) o paralelo já reduz a latência.
const PARALLEL_Q8_MIN_ELEMENTS: usize = 32_768;

/// Entrada da última ativação quantizada, nas duas codificações possíveis.
///
/// A codificação assinada é usada por Q4_K; a sem sinal (`q + 128`) por Q6_K
/// repackado. Como as duas diferem apenas pelo bit de sinal de cada quant
/// (`qs ^ 0x80`) e os `bsums` são sempre a soma dos quants assinados, uma
/// codificação pode ser derivada da outra sem re-quantizar.
struct Entry {
    content_id: u64,
    batch: usize,
    cols: usize,
    signed: Option<Arc<Vec<BlockQ8K>>>,
    unsigned: Option<Arc<Vec<BlockQ8K>>>,
}

/// Estatísticas do cache Q8_K.
///
/// Hits/misses/derivações são sempre contados; os tempos só são medidos com
/// `LOBSTER_Q8_CACHE_PROFILE=1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Q8CacheStats {
    /// Consultas atendidas pelo cache (inclui codificações derivadas).
    pub hits: u64,
    /// Consultas que quantizaram a ativação.
    pub misses: u64,
    /// Conversões assinado ↔ sem sinal feitas sem re-quantizar.
    pub derived: u64,
    /// Tempo gasto na quantização Q8_K (inclui o caminho paralelo).
    pub quantize_ns: u64,
    /// Tempo gasto na derivação da outra codificação.
    pub derive_ns: u64,
}

// O perfil do cache é opt-in para não pagar leitura de relógio no caminho normal.
fn profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("LOBSTER_Q8_CACHE_PROFILE").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

/// Cache de uma entrada para os blocos Q8_K da ativação atual.
pub(crate) struct Q8Cache {
    inner: Mutex<Option<Entry>>,
    hits: AtomicU64,
    misses: AtomicU64,
    derived: AtomicU64,
    quantize_ns: AtomicU64,
    derive_ns: AtomicU64,
}

impl Q8Cache {
    /// Cria um cache vazio.
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(None),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            derived: AtomicU64::new(0),
            quantize_ns: AtomicU64::new(0),
            derive_ns: AtomicU64::new(0),
        }
    }

    /// Lê as estatísticas acumuladas do cache.
    pub(crate) fn stats(&self) -> Q8CacheStats {
        Q8CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            derived: self.derived.load(Ordering::Relaxed),
            quantize_ns: self.quantize_ns.load(Ordering::Relaxed),
            derive_ns: self.derive_ns.load(Ordering::Relaxed),
        }
    }

    /// Zera as estatísticas acumuladas do cache.
    pub(crate) fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        self.derived.store(0, Ordering::Relaxed);
        self.quantize_ns.store(0, Ordering::Relaxed);
        self.derive_ns.store(0, Ordering::Relaxed);
    }

    /// Retorna os blocos Q8_K de `input`, quantizando uma única vez por
    /// identidade de conteúdo/forma e reutilizando as duas codificações.
    ///
    /// Com `unsigned_q8`, os quants são gravados deslocados para `u8`
    /// (`q + 128`), como exigido pelos kernels Q6_K repackados. Se a mesma
    /// ativação já estiver no cache na outra codificação, ela é derivada por
    /// XOR (`0x80`) sem re-quantizar. Quando há `pool` e o lote é grande o
    /// bastante, os tokens são quantizados em paralelo em faixas disjuntas.
    /// Retorna `None` quando o formato não usa o kernel Q8_K (Q8_0/Q4_0 ou CPU
    /// sem AVX2/FMA).
    pub(crate) fn blocks(
        &self,
        input: &Tensor,
        dtype: DType,
        batch: usize,
        cols: usize,
        unsigned_q8: bool,
        pool: Option<&SpinPool>,
    ) -> Option<Arc<Vec<BlockQ8K>>> {
        if !use_q8k_kernel(dtype) {
            return None;
        }
        let content_id = input.content_id();
        let profile = profile_enabled();
        {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.as_mut()
                && entry.content_id == content_id
                && entry.batch == batch
                && entry.cols == cols
            {
                let existing = if unsigned_q8 {
                    entry.unsigned.as_ref()
                } else {
                    entry.signed.as_ref()
                };
                if let Some(blocks) = existing {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Some(Arc::clone(blocks));
                }
                let other = if unsigned_q8 {
                    entry.signed.as_ref()
                } else {
                    entry.unsigned.as_ref()
                };
                if let Some(other) = other {
                    let start = profile.then(Instant::now);
                    let mut data = other.as_ref().clone();
                    flip_qs_encoding(&mut data);
                    if let Some(start) = start {
                        let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        self.derive_ns.fetch_add(nanos, Ordering::Relaxed);
                    }
                    let blocks = Arc::new(data);
                    if unsigned_q8 {
                        entry.unsigned = Some(Arc::clone(&blocks));
                    } else {
                        entry.signed = Some(Arc::clone(&blocks));
                    }
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.derived.fetch_add(1, Ordering::Relaxed);
                    return Some(blocks);
                }
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let start = profile.then(Instant::now);
        let (owned, borrowed) = activations(input);
        let x = borrowed.unwrap_or(&owned);
        let blocks_per_token = cols / 256;
        let total = batch * blocks_per_token;
        let blocks = match pool.filter(|pool| {
            pool.threads() > 1
                && batch >= pool.threads()
                && batch.saturating_mul(cols) >= PARALLEL_Q8_MIN_ELEMENTS
        }) {
            Some(pool) => {
                let mut slots: Vec<std::mem::MaybeUninit<BlockQ8K>> = Vec::with_capacity(total);
                // SAFETY: `MaybeUninit` aceita elementos não inicializados.
                unsafe { slots.set_len(total) };
                let base = SharedPtr::new(slots.as_mut_ptr().cast::<BlockQ8K>());
                pool.for_each_range(batch, |range| {
                    for token in range {
                        let row = &x[token * cols..(token + 1) * cols];
                        // SAFETY: cada worker escreve apenas nos blocos do seu
                        // token, dentro de `total`; a entrada é somente leitura.
                        let dst =
                            unsafe { base.slice_mut(token * blocks_per_token, blocks_per_token) };
                        q8k::quantize_into_encoded(row, dst, unsigned_q8);
                    }
                });
                let capacity = slots.capacity();
                let pointer = slots.as_mut_ptr().cast::<BlockQ8K>();
                std::mem::forget(slots);
                // SAFETY: `for_each_range(batch, ...)` cobriu todos os tokens e
                // cada um gravou seus `blocks_per_token` blocos; a capacidade
                // vem do mesmo buffer original.
                unsafe { Vec::from_raw_parts(pointer, total, capacity) }
            }
            None => {
                let mut blocks = Vec::with_capacity(total);
                for token in 0..batch {
                    let row = &x[token * cols..(token + 1) * cols];
                    if unsigned_q8 {
                        q8k::quantize_row_unsigned_into(row, &mut blocks);
                    } else {
                        q8k::quantize_row_into(row, &mut blocks);
                    }
                }
                blocks
            }
        };
        if let Some(start) = start {
            let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.quantize_ns.fetch_add(nanos, Ordering::Relaxed);
        }
        let blocks = Arc::new(blocks);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut entry = Entry {
            content_id,
            batch,
            cols,
            signed: None,
            unsigned: None,
        };
        if unsigned_q8 {
            entry.unsigned = Some(Arc::clone(&blocks));
        } else {
            entry.signed = Some(Arc::clone(&blocks));
        }
        *guard = Some(entry);
        Some(blocks)
    }
}

/// Converte os quants entre a codificação assinada e a sem sinal (`q + 128`).
///
/// O XOR do bit de sinal (`0x80`) é involutivo e preserva os `bsums`, que
/// continuam sendo a soma dos quants assinados nas duas codificações.
fn flip_qs_encoding(blocks: &mut [BlockQ8K]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd_avx2::available() {
        // SAFETY: AVX2/FMA detectados; cada bloco tem 256 bytes em `qs`.
        unsafe { flip_qs_encoding_avx2(blocks) };
        return;
    }
    for block in blocks {
        for quant in &mut block.qs {
            *quant = (*quant as u8 ^ 0x80) as i8;
        }
    }
}

/// Versão AVX2 da conversão de codificação dos quants.
///
/// # Safety
/// Requer AVX2; `blocks` pode ser vazio e cada bloco tem `qs[256]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn flip_qs_encoding_avx2(blocks: &mut [BlockQ8K]) {
    let mask = std::arch::x86_64::_mm256_set1_epi8(-128i8);
    for block in blocks {
        let ptr = block.qs.as_mut_ptr();
        for offset in (0..256).step_by(32) {
            // SAFETY: `offset + 32 <= 256` dentro de `qs`.
            unsafe {
                let value = std::arch::x86_64::_mm256_loadu_si256(
                    ptr.add(offset).cast::<std::arch::x86_64::__m256i>(),
                );
                let flipped = std::arch::x86_64::_mm256_xor_si256(value, mask);
                std::arch::x86_64::_mm256_storeu_si256(
                    ptr.add(offset).cast::<std::arch::x86_64::__m256i>(),
                    flipped,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::SpinPool;
    use lobster_core_tensor::{DType, Shape, Tensor};

    fn values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
                unit * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn codificacao_oposta_e_derivada_sem_requantizar() {
        let (batch, cols) = (4usize, 512usize);
        let input = Tensor::from_f32(Shape::new(vec![batch, cols]), values(batch * cols, 0x9B9B))
            .expect("entrada");
        let cache = Q8Cache::new();
        let signed = cache
            .blocks(&input, DType::Q4_K, batch, cols, false, None)
            .expect("assinada");
        let derived = cache
            .blocks(&input, DType::Q6_K, batch, cols, true, None)
            .expect("derivada");
        // A derivação atende pela mesma ativação, mesmo mudando o tipo do peso.
        let stats = cache.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.derived, 1);
        // A derivada é idêntica à quantização sem sinal direta.
        let direct = Q8Cache::new()
            .blocks(&input, DType::Q6_K, batch, cols, true, None)
            .expect("direta");
        for (index, (a, b)) in derived.iter().zip(direct.iter()).enumerate() {
            assert_eq!(a.qs, b.qs, "bloco {index}");
            assert_eq!(a.bsums, b.bsums, "bloco {index}");
            assert_eq!(a.d.to_bits(), b.d.to_bits(), "bloco {index}");
        }
        // E a volta para assinada reaproveita a entrada sem nova quantização.
        let back = cache
            .blocks(&input, DType::Q4_K, batch, cols, false, None)
            .expect("assinada de volta");
        assert!(Arc::ptr_eq(&signed, &back));
        // Mutar o tensor muda a identidade e força nova quantização.
        let mut mutable = input.clone();
        mutable.as_f32_mut().expect("F32 mutável")[0] += 1.0;
        let changed = cache
            .blocks(&mutable, DType::Q4_K, batch, cols, false, None)
            .expect("mutada");
        assert!(!Arc::ptr_eq(&signed, &changed));
        assert_eq!(cache.stats().misses, 2);
    }

    #[test]
    fn quantizacao_paralela_concorda_com_serial() {
        let (batch, cols) = (16usize, 2048usize);
        let input = Tensor::from_f32(Shape::new(vec![batch, cols]), values(batch * cols, 0x8A8A))
            .expect("entrada");
        let pool = SpinPool::new(4).expect("pool");
        for unsigned_q8 in [false, true] {
            let serial = Q8Cache::new()
                .blocks(&input, DType::Q4_K, batch, cols, unsigned_q8, None)
                .expect("serial");
            let parallel = Q8Cache::new()
                .blocks(&input, DType::Q4_K, batch, cols, unsigned_q8, Some(&pool))
                .expect("paralelo");
            assert_eq!(serial.len(), parallel.len());
            for (index, (a, b)) in serial.iter().zip(parallel.iter()).enumerate() {
                assert_eq!(a.d.to_bits(), b.d.to_bits(), "bloco {index} escala");
                assert_eq!(a.qs, b.qs, "bloco {index} quants");
                assert_eq!(a.bsums, b.bsums, "bloco {index} bsums");
            }
        }
    }
}
