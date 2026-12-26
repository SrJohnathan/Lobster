//! Repack Q6_K para o layout 8×8 expandido usado pelo GEMM AVX2/VNNI.
//!
//! Cada grupo de 8 linhas e bloco de 256 colunas vira um bloco contíguo de
//! 2224 bytes (contra 1680 bytes originais; +32,4%), com os valores de 6 bits
//! já combinados na ordem das colunas:
//!
//! - `0..16`: `d` (F16) das 8 linhas, na ordem natural;
//! - `16..144`: escalas das 8 linhas por grupo de 16 colunas (`16 × 8` i8);
//! - `144..2192`: 64 pedaços de 32 bytes; o pedaço `g` guarda, para cada
//!   linha, os 4 bytes das colunas `4g..4g+4` (8 linhas × 4 colunas), com o
//!   quant já centralizado em `-32..=31` (complemento de dois);
//! - `2192..2224`: correção constante por linha (`8 × i32` little-endian):
//!   `-128 × Σ_grupo escala × Σ_16col (q - 32)`.
//!
//! Os quants centralizados tornam o peso um inteiro `i8` assinado. Com a
//! ativação Q8_K deslocada para `u8` (`q8 + 128`, ou seja, `q8 ^ 0x80`), o
//! `vpdpbusd` dispensa a subtração por token dos `bsums` em cada grupo: o
//! deslocamento da ativação vira a correção constante gravada no bloco.

use lobster_core_quant::q6_k;

use crate::pool::SpinPool;
use crate::shared_ptr::SharedPtr;

/// Linhas agrupadas por bloco repackado.
pub(crate) const GROUP_ROWS: usize = 8;
/// Grupos de 16 colunas por bloco Q6_K.
pub(crate) const SCALE_GROUPS: usize = q6_k::BLOCK_VALUES / 16;
/// Pedaços de 4 colunas por bloco Q6_K.
#[cfg(target_arch = "x86_64")]
pub(crate) const CHUNKS: usize = q6_k::BLOCK_VALUES / 4;
/// Deslocamento de `d` no bloco repackado.
pub(crate) const D_OFFSET: usize = 0;
/// Deslocamento das escalas no bloco repackado.
pub(crate) const SCALES_OFFSET: usize = 16;
/// Deslocamento dos quants expandidos no bloco repackado.
pub(crate) const QBYTES_OFFSET: usize = 144;
/// Bytes de quants expandidos (8 linhas × 256 colunas).
pub(crate) const QBYTES_BYTES: usize = GROUP_ROWS * q6_k::BLOCK_VALUES;
/// Deslocamento da correção constante por linha no bloco repackado.
pub(crate) const CORR_OFFSET: usize = QBYTES_OFFSET + QBYTES_BYTES;
/// Bytes da correção constante (8 linhas × i32).
pub(crate) const CORR_BYTES: usize = GROUP_ROWS * 4;
/// Tamanho em bytes de um bloco repackado (8 linhas × 256 colunas).
pub(crate) const BLOCK_BYTES: usize = CORR_OFFSET + CORR_BYTES;

/// Indica se o repack Q6_K pode ser usado para a forma informada.
pub(crate) fn eligible(rows: usize, cols: usize) -> bool {
    rows % GROUP_ROWS == 0 && cols % q6_k::BLOCK_VALUES == 0
}

/// Quantidade de bytes do tensor Q6_K repackado para a forma informada.
///
/// Retorna `None` quando a forma não é elegível ou o tamanho excede `usize`.
pub(crate) fn repacked_bytes(rows: usize, cols: usize) -> Option<usize> {
    if !eligible(rows, cols) {
        return None;
    }
    let groups = rows / GROUP_ROWS;
    let column_blocks = cols / q6_k::BLOCK_VALUES;
    groups.checked_mul(column_blocks)?.checked_mul(BLOCK_BYTES)
}

/// Repacka os bytes Q6_K em série (referência para os testes).
///
/// Retorna `None` quando a forma ou o tamanho dos dados não são compatíveis.
#[cfg(test)]
pub(crate) fn repack(data: &[u8], rows: usize, cols: usize) -> Option<Vec<u8>> {
    repack_with_pool(data, rows, cols, None)
}

/// Repacka os bytes Q6_K distribuindo os grupos de 8 linhas no `pool`.
///
/// Cada worker escreve apenas nos seus grupos, então o resultado é idêntico
/// ao de [`repack`]. Usa o pool somente acima do limiar compartilhado com o
/// repack Q4_K ([`crate::q4_k_8x8::PARALLEL_REPACK_MIN_BYTES`]).
pub(crate) fn repack_with_pool(
    data: &[u8],
    rows: usize,
    cols: usize,
    pool: Option<&SpinPool>,
) -> Option<Vec<u8>> {
    let total = repacked_bytes(rows, cols)?;
    let column_blocks = cols / q6_k::BLOCK_VALUES;
    let row_bytes = column_blocks * q6_k::BLOCK_BYTES;
    let expected = rows.checked_mul(row_bytes)?;
    if data.len() != expected {
        return None;
    }
    let groups = rows / GROUP_ROWS;
    let group_bytes = column_blocks * BLOCK_BYTES;
    let mut output = vec![0u8; total];
    let base = SharedPtr::new(output.as_mut_ptr());
    let fill = |range: std::ops::Range<usize>| {
        for group in range {
            // SAFETY: cada grupo de saída é contíguo, está dentro de
            // `groups * group_bytes` e pertence a um único worker.
            let dst = unsafe { base.slice_mut(group * group_bytes, group_bytes) };
            for block in 0..column_blocks {
                let mut sources: [&[u8]; GROUP_ROWS] = [&[]; GROUP_ROWS];
                for (row, slot) in sources.iter_mut().enumerate() {
                    let start = (group * GROUP_ROWS + row) * row_bytes + block * q6_k::BLOCK_BYTES;
                    *slot = &data[start..start + q6_k::BLOCK_BYTES];
                }
                let dst_start = block * BLOCK_BYTES;
                repack_block(&sources, &mut dst[dst_start..dst_start + BLOCK_BYTES]);
            }
        }
    };
    match pool {
        Some(pool) if total >= crate::q4_k_8x8::PARALLEL_REPACK_MIN_BYTES && groups > 1 => {
            pool.for_each_range(groups, fill);
        }
        _ => fill(0..groups),
    }
    Some(output)
}

/// Grava um quant centralizado (`-32..=31`) na posição `(linha, coluna)`.
#[inline]
fn write_value(block: &mut [u8], row: usize, col: usize, quant: i32) {
    let chunk = col / 4;
    let lane = col % 4;
    block[QBYTES_OFFSET + chunk * 32 + row * 4 + lane] = (quant as i8) as u8;
}

/// Repacka um bloco de 8 linhas × 256 colunas para o layout expandido.
///
/// Além dos quants centralizados, grava a correção constante de cada linha
/// usada pelo kernel com ativação Q8_K deslocada para `u8`.
fn repack_block(sources: &[&[u8]; GROUP_ROWS], dst: &mut [u8]) {
    for (row, source) in sources.iter().enumerate() {
        dst[D_OFFSET + row * 2..D_OFFSET + row * 2 + 2]
            .copy_from_slice(&source[208..q6_k::BLOCK_BYTES]);
        for group in 0..SCALE_GROUPS {
            dst[SCALES_OFFSET + group * GROUP_ROWS + row] = source[192 + group];
        }
        // Combina nibbles baixos (`ql`) e os 2 bits altos (`qh`) na ordem de
        // `q6_k::dequantize_block`; `q` em `0..=63` vira `q - 32` assinado.
        let mut group_sums = [0i32; SCALE_GROUPS];
        let ql = &source[..128];
        let qh = &source[128..192];
        for half in 0..2 {
            let ql_base = half * 64;
            let qh_base = half * 32;
            let out_base = half * 128;
            for l in 0..32 {
                let qh_byte = qh[qh_base + l];
                let ql_low = ql[ql_base + l];
                let ql_high = ql[ql_base + 32 + l];
                let q1 = i32::from(((ql_low & 0x0F) | ((qh_byte & 0x03) << 4)) as i8) - 32;
                let q2 = i32::from(((ql_high & 0x0F) | (((qh_byte >> 2) & 0x03) << 4)) as i8) - 32;
                let q3 = i32::from(((ql_low >> 4) | (((qh_byte >> 4) & 0x03) << 4)) as i8) - 32;
                let q4 = i32::from(((ql_high >> 4) | (((qh_byte >> 6) & 0x03) << 4)) as i8) - 32;
                let cols = [
                    (out_base + l, q1),
                    (out_base + l + 32, q2),
                    (out_base + l + 64, q3),
                    (out_base + l + 96, q4),
                ];
                for (col, quant) in cols {
                    write_value(dst, row, col, quant);
                    group_sums[col / 16] += quant;
                }
            }
        }
        let mut corr = 0i64;
        for (group, &sum) in group_sums.iter().enumerate() {
            let scale = i32::from(source[192 + group] as i8);
            corr += i64::from(scale) * i64::from(sum);
        }
        let corr = (-corr * 128) as i32;
        dst[CORR_OFFSET + row * 4..CORR_OFFSET + row * 4 + 4].copy_from_slice(&corr.to_le_bytes());
    }
}

/// Lê o quant centralizado (`-32..=31`) da linha e coluna informadas.
///
/// Usado apenas por testes para conferir o layout.
#[cfg(test)]
pub(crate) fn packed_value(block: &[u8], row: usize, col: usize) -> i8 {
    let chunk = col / 4;
    let lane = col % 4;
    block[QBYTES_OFFSET + chunk * 32 + row * 4 + lane] as i8
}

#[cfg(test)]
#[path = "q6_k_8x8_tests.rs"]
mod tests;
