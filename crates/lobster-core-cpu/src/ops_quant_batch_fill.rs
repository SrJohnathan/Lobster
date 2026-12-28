//! Rotinas auxiliares de escrita direta (F32) e transposição (F16) para
//! `mat_mul` quantizado em lote.

use crate::ops_quant::dot_row_with;
use crate::q8k::BlockQ8K;
#[cfg(target_arch = "x86_64")]
use crate::repacked::RepackedWeight;
use crate::shared_ptr::SharedPtr;
use lobster_core_tensor::{DType, F16, Tensor};

/// Escreve os resultados do grupo 8×8 direto em `out[t * rows + group * 8..]`.
#[cfg(target_arch = "x86_64")]
pub(crate) fn fill_group_direct(
    packed: &dyn RepackedWeight,
    group: usize,
    blocks: &[BlockQ8K],
    batch: usize,
    rows: usize,
    out: &mut [f32],
) {
    let base = SharedPtr::new(out.as_mut_ptr());
    // SAFETY: acesso exclusivo na mesma thread dentro de `batch * rows`.
    unsafe { fill_group_direct_ptr(packed, group, blocks, batch, rows, &base) };
}

/// Escreve 8 floats contíguos por token direto no ponteiro compartilhado de saída.
///
/// # Safety
/// O chamador garante que `[group * 8, group * 8 + 8)` em cada token é exclusivo
/// deste worker e está dentro da alocação de `base` (`batch * rows`).
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn fill_group_direct_ptr(
    packed: &dyn RepackedWeight,
    group: usize,
    blocks: &[BlockQ8K],
    batch: usize,
    rows: usize,
    base: &SharedPtr<f32>,
) {
    let col_offset = group * 8;
    // SAFETY: repassado pelo chamador para as faixas disjuntas deste grupo.
    unsafe {
        for_each_group_chunk(packed, group, blocks, batch, |t, values| {
            for (m, row_values) in values.iter().enumerate() {
                base.slice_mut((t + m) * rows + col_offset, 8)
                    .copy_from_slice(row_values);
            }
        });
    }
}

/// Preenche `slots[row * batch + t]` para saída F16 (caminho de fallback).
#[cfg(target_arch = "x86_64")]
pub(crate) fn fill_group_temp(
    packed: &dyn RepackedWeight,
    group: usize,
    blocks: &[BlockQ8K],
    batch: usize,
    slots: &mut [f32],
) {
    debug_assert_eq!(slots.len(), 8 * batch);
    // SAFETY: `slots` é exclusivo e possui `8 * batch` posições.
    unsafe {
        for_each_group_chunk(packed, group, blocks, batch, |t, values| {
            for (m, row_values) in values.iter().enumerate() {
                for (row, &value) in row_values.iter().enumerate() {
                    slots[row * batch + t + m] = value;
                }
            }
        });
    }
}

/// Indica se o tile de 16 tokens pode ser usado no prefill.
///
/// `LOBSTER_GEMM16=0` força o caminho antigo de GEMM4 em blocos de 4 tokens
/// para comparação A/B e diagnóstico.
fn gemm16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("LOBSTER_GEMM16").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Aplica GEMM4 no grupo 8×8 e entrega cada bloco de tokens ao `emit`.
///
/// Blocos finais com 1–3 tokens são completados com cópias do primeiro token
/// do bloco; os resultados extras são descartados. Isso evita um GEMV
/// repackado separado só para a cauda do lote.
///
/// # Safety
/// O chamador garante AVX2+FMA (garantido pelo repack) e segurança de `emit`.
#[cfg(target_arch = "x86_64")]
unsafe fn for_each_group_chunk(
    packed: &dyn RepackedWeight,
    group: usize,
    blocks: &[BlockQ8K],
    batch: usize,
    mut emit: impl FnMut(usize, &[[f32; 8]]),
) {
    let per_token = packed.blocks_per_row();
    let group_bytes = packed.group(group);
    let mut t = 0usize;
    if gemm16_enabled() {
        while t + 16 <= batch {
            let first = &blocks[t * per_token..(t + 1) * per_token];
            let mut q8_refs: [&[BlockQ8K]; 16] = [first; 16];
            for (offset, slot) in q8_refs.iter_mut().enumerate() {
                *slot = &blocks[(t + offset) * per_token..(t + offset + 1) * per_token];
            }
            let mut values = [[0.0f32; 8]; 16];
            // SAFETY: AVX2+FMA garantido pelo repack; os blocos cobrem as colunas.
            unsafe {
                packed.gemm16(group_bytes, per_token, &q8_refs, &mut values);
            }
            emit(t, &values);
            t += 16;
        }
    }
    while t < batch {
        let available = (batch - t).min(4);
        let first = &blocks[t * per_token..(t + 1) * per_token];
        let mut q8_refs: [&[BlockQ8K]; 4] = [first; 4];
        for (offset, slot) in q8_refs.iter_mut().take(available).enumerate() {
            *slot = &blocks[(t + offset) * per_token..(t + offset + 1) * per_token];
        }
        let mut values = [[0.0f32; 8]; 4];
        // SAFETY: AVX2+FMA garantido pelo repack; os blocos cobrem as colunas.
        unsafe {
            packed.gemm4(group_bytes, per_token, &q8_refs, &mut values);
        }
        emit(t, &values[..available]);
        t += available;
    }
}

/// Escreve os produtos da linha `row` direto em `base[t * rows + row]`.
///
/// # Safety
/// O chamador garante que `row` é exclusivo deste worker e está em `0..rows`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fill_row_direct(
    row_data: &[u8],
    x: &[f32],
    q8: Option<&[BlockQ8K]>,
    per_token: usize,
    cols: usize,
    dtype: DType,
    base: &SharedPtr<f32>,
    row: usize,
    rows: usize,
    batch: usize,
) {
    // SAFETY: `row` é exclusivo deste worker dentro de `batch * rows`.
    unsafe {
        for_each_row_chunk(row_data, x, q8, per_token, cols, dtype, batch, |t, vals| {
            for (m, &value) in vals.iter().enumerate() {
                base.write((t + m) * rows + row, value);
            }
        });
    }
}

/// Preenche `slots[t]` para saída F16 (caminho de fallback).
pub(crate) fn fill_row_temp(
    row_data: &[u8],
    x: &[f32],
    q8: Option<&[BlockQ8K]>,
    per_token: usize,
    cols: usize,
    dtype: DType,
    slots: &mut [f32],
) {
    let batch = slots.len();
    // SAFETY: `slots` é exclusivo e possui `batch` posições.
    unsafe {
        for_each_row_chunk(row_data, x, q8, per_token, cols, dtype, batch, |t, vals| {
            slots[t..t + vals.len()].copy_from_slice(vals);
        });
    }
}

/// Aplica `group4` (quando há Q8_K) ou `dot_row_with` em cada bloco de tokens.
///
/// # Safety
/// Requer que `emit` respeite os limites de saída para `t..t + vals.len()`.
#[allow(clippy::too_many_arguments)]
unsafe fn for_each_row_chunk(
    row_data: &[u8],
    x: &[f32],
    q8: Option<&[BlockQ8K]>,
    per_token: usize,
    cols: usize,
    dtype: DType,
    batch: usize,
    mut emit: impl FnMut(usize, &[f32]),
) {
    let mut t = 0usize;
    // O kernel de 4 tokens cobre os formatos K-quant com ativações Q8_K;
    // blocos menores ou formatos sem Q8_K seguem no laço por token.
    #[cfg(target_arch = "x86_64")]
    if let Some(blocks) = q8.filter(|_| {
        matches!(
            dtype,
            DType::Q4_K | DType::Q5_K | DType::Q6_K | DType::IQ4_XS
        )
    }) {
        while t + 4 <= batch {
            let q8_refs = [
                &blocks[t * per_token..(t + 1) * per_token],
                &blocks[(t + 1) * per_token..(t + 2) * per_token],
                &blocks[(t + 2) * per_token..(t + 3) * per_token],
                &blocks[(t + 3) * per_token..(t + 4) * per_token],
            ];
            let mut out = [0.0f32; 4];
            // SAFETY: `q8` só existe com AVX2+FMA e formato K-quant completo.
            unsafe {
                match dtype {
                    DType::Q4_K => {
                        crate::simd_avx2::q4_k_q8_k_group4_avx2(row_data, &q8_refs, &mut out);
                    }
                    DType::Q5_K => {
                        crate::simd_avx2::q5_k_q8_k_group4_avx2(row_data, &q8_refs, &mut out);
                    }
                    DType::Q6_K => {
                        crate::simd_avx2::q6_k_q8_k_group4_avx2(row_data, &q8_refs, &mut out);
                    }
                    DType::IQ4_XS => {
                        crate::simd_avx2::iq4_xs_q8_k_group4_avx2(row_data, &q8_refs, &mut out);
                    }
                    _ => unreachable!("q8 só é preparado para formatos K-quant"),
                }
            }
            emit(t, &out);
            t += 4;
        }
    }
    while t < batch {
        let q8_t = q8.map(|all| &all[t * per_token..(t + 1) * per_token]);
        let value = dot_row_with(row_data, &x[t * cols..(t + 1) * cols], q8_t, dtype);
        emit(t, std::slice::from_ref(&value));
        t += 1;
    }
}

/// Transpõe `temp` `[linhas, batch]` para a saída F16 `[batch, linhas]`.
pub(crate) fn write_transposed_f16(temp: &[f32], output: &mut Tensor, rows: usize, batch: usize) {
    if let Some(out) = output.as_f16_mut() {
        for row in 0..rows {
            for t in 0..batch {
                out[t * rows + row] = F16::from_f32(temp[row * batch + t]);
            }
        }
    } else {
        unreachable!("saída F32 é escrita diretamente sem transposição");
    }
}
