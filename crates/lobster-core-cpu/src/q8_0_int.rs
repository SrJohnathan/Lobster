//! Quantização e execução Q8_0 × Q8_0 com ativações quantizadas.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use lobster_core_backend::BackendError;
use lobster_core_quant::q8_0;
use lobster_core_tensor::{F16, Tensor};

use crate::cpu::CpuBackend;
use crate::ops_quant::{QuantMatrix, activations};
use crate::pool::SpinPool;
use crate::shared_ptr::SharedPtr;

#[path = "q8_0_kernel.rs"]
mod kernel;

#[path = "q8_0_gemm4.rs"]
mod gemm4;

#[path = "q8_0_quant.rs"]
mod quant;

use quant::quantize;

#[path = "q8_0_repack.rs"]
mod repack;
pub(super) use repack::Packed;

#[cfg(test)]
#[path = "q8_0_repack_test.rs"]
mod repack_test;

/// Indica se os kernels Q8_0 podem usar AVX-VNNI (padrão quando disponível;
/// `LOBSTER_Q8_0_VNNI=0` força o caminho AVX2 para comparação).
pub(super) fn vnni_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::simd_avx2::vnni_available()
            && std::env::var_os("LOBSTER_Q8_0_VNNI").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Calcula uma linha Q8_0 com blocos preparados.
///
/// # Safety
/// Requer AVX2/FMA e um bloco de entrada por bloco de peso.
pub(super) unsafe fn dot(row: &[u8], blocks: &[Block]) -> f32 {
    // SAFETY: o chamador garante os recursos e os limites dos blocos.
    unsafe { kernel::dot(row, blocks) }
}

/// Escala F16 expandida, 32 quants de ativação em -127..=127 e sua soma.
///
/// A soma é usada pelo kernel VNNI para deslocar pesos em `w ^ 0x80` sem
/// perder exatidão; é exata em i32 e cabe em f32.
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub(super) d: f32,
    pub(super) qs: [i8; 32],
    pub(super) sum: i32,
}

struct Entry {
    id: u64,
    batch: usize,
    cols: usize,
    blocks: Arc<Vec<Block>>,
}

/// Pesos repackados em cache e total de bytes comprometidos por eles.
#[derive(Default)]
struct PackedCache {
    weights: HashMap<u64, Arc<Packed>>,
    bytes: usize,
}

/// Cache de uma ativação Q8_0, compartilhado entre projeções.
pub(super) struct Cache {
    enabled: bool,
    repack_enabled: bool,
    repack_denied: AtomicBool,
    budget: usize,
    entry: Mutex<Option<Entry>>,
    packed: Mutex<PackedCache>,
}

impl Cache {
    /// Cria o cache. O caminho inteiro é o padrão em `x86_64` com AVX2/FMA e
    /// pode ser desligado com `LOBSTER_Q8_0_INTEGER=0`. O repack 8×8 exige
    /// F16C, respeita um orçamento de memória ([`repack_budget`]) e pode ser
    /// desligado com `LOBSTER_Q8_0_REPACK=0`.
    pub(super) fn new() -> Self {
        let enabled = crate::simd_avx2::available()
            && std::env::var_os("LOBSTER_Q8_0_INTEGER").as_deref()
                != Some(std::ffi::OsStr::new("0"));
        let repack_enabled = enabled
            && crate::simd_avx2::f16c_available()
            && std::env::var_os("LOBSTER_Q8_0_REPACK").as_deref()
                != Some(std::ffi::OsStr::new("0"));
        Self::with_budget(enabled, repack_enabled, repack_budget())
    }

    // Construtor com limites explícitos, usado pelos testes de orçamento.
    fn with_budget(enabled: bool, repack_enabled: bool, budget: usize) -> Self {
        Self {
            enabled,
            repack_enabled,
            repack_denied: AtomicBool::new(false),
            budget,
            entry: Mutex::new(None),
            packed: Mutex::new(PackedCache::default()),
        }
    }

    /// Bytes da cópia repackada quando o peso é elegível ao layout 8×8.
    ///
    /// O layout repackado tem o mesmo tamanho do original: um bloco de 32
    /// valores (34 bytes) por linha vira 272 bytes para 8 linhas × 32 colunas.
    pub(super) fn eligible_bytes(&self, weight: &Tensor) -> Option<usize> {
        if !self.repack_enabled || weight.dtype() != lobster_core_tensor::DType::Q8_0 {
            return None;
        }
        let dims = weight.shape().dims();
        if dims.len() != 2
            || dims[0] == 0
            || dims[0] % 8 != 0
            || dims[1] == 0
            || dims[1] % q8_0::BLOCK_VALUES != 0
        {
            return None;
        }
        dims[0]
            .checked_mul(dims[1])?
            .checked_div(q8_0::BLOCK_VALUES)?
            .checked_mul(q8_0::BLOCK_BYTES)
    }

    /// Indica se o total de pesos elegíveis cabe no orçamento do repack.
    pub(super) fn repack_fits(&self, total_bytes: usize) -> bool {
        self.repack_enabled && total_bytes <= self.budget
    }

    /// Bloqueia qualquer repack posterior (decisão tudo-ou-nada da carga).
    pub(super) fn deny_repack(&self) {
        self.repack_denied.store(true, Ordering::Relaxed);
    }

    /// Repack opcional por identidade do peso. Formas inelegíveis, pesos que
    /// não cabem no orçamento e falhas de tamanho retornam `None`.
    ///
    /// Com `pool`, a cópia inicial é preparada em paralelo pelos grupos de
    /// oito linhas; o resultado fica em cache pelo identificador do tensor.
    pub(super) fn packed(&self, weight: &Tensor, pool: Option<&SpinPool>) -> Option<Arc<Packed>> {
        if self.repack_denied.load(Ordering::Relaxed) {
            return None;
        }
        let bytes = self.eligible_bytes(weight)?;
        let dims = weight.shape().dims();
        let key = weight.content_id();
        let mut cache = self
            .packed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(packed) = cache.weights.get(&key) {
            return Some(Arc::clone(packed));
        }
        if cache.bytes.saturating_add(bytes) > self.budget {
            return None;
        }
        let packed = Arc::new(Packed::new(weight.as_bytes()?, dims[0], dims[1], pool)?);
        cache.bytes = cache.bytes.saturating_add(bytes);
        cache.weights.insert(key, Arc::clone(&packed));
        Some(packed)
    }

    /// Quantiza uma vez por identidade e forma. Entradas não representáveis
    /// em escala F16 retornam `None` para preservar o caminho F32.
    pub(super) fn blocks(
        &self,
        input: &Tensor,
        batch: usize,
        cols: usize,
    ) -> Option<Arc<Vec<Block>>> {
        if !self.enabled || cols % q8_0::BLOCK_VALUES != 0 {
            return None;
        }
        let id = input.content_id();
        {
            let guard = self
                .entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.as_ref()
                && entry.id == id
                && entry.batch == batch
                && entry.cols == cols
            {
                return Some(Arc::clone(&entry.blocks));
            }
        }
        let (owned, borrowed) = activations(input);
        let blocks = quantize(borrowed.unwrap_or(&owned))?;
        let blocks = Arc::new(blocks);
        let mut guard = self
            .entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(Entry {
            id,
            batch,
            cols,
            blocks: Arc::clone(&blocks),
        });
        Some(blocks)
    }
}

/// Orçamento para a cópia repackada dos pesos Q8_0, em bytes.
///
/// A cópia repackada é memória privada comprometida; os pesos originais
/// continuam no mmap do arquivo (páginas de arquivo recuperáveis pelo
/// sistema). Para não comprometer modelos grandes, o padrão é metade da
/// memória física disponível (4 GiB se não for possível detectá-la).
/// `LOBSTER_Q8_0_REPACK_MAX_MB` sobrescreve o valor em MiB; `0` desliga o
/// repack sem desligar o caminho inteiro.
fn repack_budget() -> usize {
    if let Some(mib) = std::env::var("LOBSTER_Q8_0_REPACK_MAX_MB")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
    {
        return usize::try_from(mib.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX);
    }
    let fallback = 8u64 * 1024 * 1024 * 1024;
    let available = crate::memory::available_bytes().unwrap_or(fallback);
    usize::try_from(available / 2).unwrap_or(usize::MAX)
}

/// Executa produto com saída `[batch, rows]` ou vetor de linhas para batch 1.
/// O chamador valida formas e detecta AVX2/FMA antes de entrar neste caminho.
pub(super) fn product(
    weight: &Tensor,
    blocks: &[Block],
    batch: usize,
    output: &mut Tensor,
    pool: Option<&SpinPool>,
    packed: Option<&Packed>,
) -> Result<(), BackendError> {
    let matrix = QuantMatrix::new(weight)?;
    let per_token = matrix.cols / 32;
    let rows = matrix.rows;
    let mut temp = Vec::new();
    let dest = if let Some(out) = output.as_f32_mut() {
        out
    } else {
        temp.resize(rows * batch, 0.0);
        &mut temp
    };
    let target = SharedPtr::new(dest.as_mut_ptr());
    if let Some(packed) = packed {
        let fill = |range: std::ops::Range<usize>| {
            for group in range {
                let mut token = 0usize;
                while token + 4 <= batch {
                    let first = token * per_token;
                    let inputs: [&[Block]; 4] = [
                        &blocks[first..first + per_token],
                        &blocks[first + per_token..first + 2 * per_token],
                        &blocks[first + 2 * per_token..first + 3 * per_token],
                        &blocks[first + 3 * per_token..first + 4 * per_token],
                    ];
                    // SAFETY: o cache validou F16C/AVX2/FMA e o grupo tem oito linhas.
                    let values = unsafe { packed.gemm4(group, inputs) };
                    for (offset, row_values) in values.iter().enumerate() {
                        // SAFETY: o grupo pertence a um único worker em todos os tokens.
                        unsafe {
                            target
                                .slice_mut((token + offset) * rows + group * 8, 8)
                                .copy_from_slice(row_values)
                        };
                    }
                    token += 4;
                }
                while token < batch {
                    let x = &blocks[token * per_token..(token + 1) * per_token];
                    // SAFETY: o cache validou F16C/AVX2/FMA e o grupo tem oito linhas.
                    let values = unsafe { packed.dot(group, x) };
                    // SAFETY: o grupo pertence a um único worker em todos os tokens.
                    unsafe {
                        target
                            .slice_mut(token * rows + group * 8, 8)
                            .copy_from_slice(&values)
                    };
                    token += 1;
                }
            }
        };
        if let Some(pool) = pool {
            pool.for_each_range(rows / 8, fill);
        } else {
            fill(0..rows / 8);
        }
    } else {
        let fill = |range: std::ops::Range<usize>| {
            for row in range {
                for token in 0..batch {
                    let x = &blocks[token * per_token..(token + 1) * per_token];
                    // SAFETY: AVX2/FMA e blocos completos foram validados pelo chamador.
                    let value = unsafe { kernel::dot(matrix.row(row), x) };
                    // SAFETY: cada linha pertence a um único worker em todos os tokens.
                    unsafe { target.write(token * rows + row, value) };
                }
            }
        };
        if let Some(pool) = pool {
            pool.for_each_range(rows, fill);
        } else {
            fill(0..rows);
        }
    }
    if !temp.is_empty()
        && let Some(out) = output.as_f16_mut()
    {
        for (slot, value) in out.iter_mut().zip(temp) {
            *slot = F16::from_f32(value);
        }
    }
    Ok(())
}

/// Executa projeções Q8_0 elegíveis com uma ativação e um despacho compartilhados.
pub(super) fn group(
    cpu: &CpuBackend,
    products: &mut [(&Tensor, &mut Tensor)],
    blocks: &[Block],
) -> Result<(), BackendError> {
    let mut projections = Vec::with_capacity(products.len());
    let mut total = 0usize;
    for (weight, output) in products {
        let matrix = QuantMatrix::new(weight)?;
        let dest = SharedPtr::new(
            output
                .as_f32_mut()
                .expect("grupo F32 validado")
                .as_mut_ptr(),
        );
        let start = total;
        total += matrix.rows / 8;
        projections.push((matrix, dest, start, cpu.q8_0_packed(weight)));
    }
    let pool = cpu.pool().expect("grupo paralelo validado");
    pool.for_each_range(total, |range| {
        for (matrix, dest, start, packed) in &projections {
            let first = range.start.saturating_sub(*start).min(matrix.rows / 8);
            let end = range.end.saturating_sub(*start).min(matrix.rows / 8);
            for group in first..end {
                if let Some(packed) = packed {
                    // SAFETY: o cache validou os recursos e o grupo é completo.
                    let values = unsafe { packed.dot(group, blocks) };
                    // SAFETY: cada grupo de saída pertence a um único worker.
                    unsafe { dest.slice_mut(group * 8, 8).copy_from_slice(&values) };
                } else {
                    for row in group * 8..group * 8 + 8 {
                        // SAFETY: a CPU detectou AVX2/FMA e a faixa pertence a este worker.
                        let value = unsafe { dot(matrix.row(row), blocks) };
                        // SAFETY: a saída F32 validada tem uma posição exclusiva por linha.
                        unsafe { dest.write(row, value) };
                    }
                }
            }
        }
    });
    Ok(())
}

#[cfg(test)]
#[path = "q8_0_int_tests.rs"]
mod tests;
