//! Repack Q4_K para o layout intercalado 8×8 usado pelos kernels AVX2.
//!
//! O layout segue `block_q4_Kx8` de `ggml-cpu/repack.cpp` do llama.cpp
//! (licença MIT), adaptado aos tipos do Lobster. O tamanho total não muda:
//! cada bloco Q4_K de 144 bytes continua ocupando 144 bytes; oito linhas
//! consecutivas são agrupadas e seus blocos são intercalados. Por grupo de
//! 8 linhas e coluna de bloco `x` há um bloco de 1152 bytes:
//!
//! - `0..16`: `d` (F16) das 8 linhas;
//! - `16..32`: `dmin` (F16) das 8 linhas;
//! - `32..128`: `scales` das 8 linhas (8 sub-blocos × 12 bytes);
//! - `128..1152`: `qs` intercalado em pedaços de 8 bytes por linha.

use lobster_core_quant::q4_k;

use crate::pool::SpinPool;
use crate::shared_ptr::SharedPtr;

/// Linhas agrupadas por bloco repackado.
pub(crate) const GROUP_ROWS: usize = 8;
/// Blocos Q4_K agrupados por bloco repackado.
pub(crate) const GROUP_BLOCKS: usize = 8;
/// Tamanho em bytes de um grupo repackado (8 blocos originais).
pub(crate) const GROUP_BYTES: usize = GROUP_BLOCKS * q4_k::BLOCK_BYTES;

/// Tamanho mínimo do tensor para distribuir o repack no pool.
///
/// Abaixo disso o custo de despacho (~20 µs) supera o ganho; matrizes como as
/// do TinyLlama e do Gemma 4 ficam bem acima e são repackadas em paralelo.
pub(crate) const PARALLEL_REPACK_MIN_BYTES: usize = 256 * 1024;

/// Posição inicial da tabela `scales` dentro do bloco repackado.
const SCALES_OFFSET: usize = 32;
/// Posição inicial dos quants `qs` dentro do bloco repackado.
const QS_OFFSET: usize = 128;

/// Indica se o repack 8×8 pode ser usado para a forma informada.
pub(crate) fn eligible(rows: usize, cols: usize) -> bool {
    rows % GROUP_ROWS == 0 && cols % q4_k::BLOCK_VALUES == 0
}

/// Quantidade de bytes do tensor repackado para a forma informada.
///
/// Retorna `None` quando a forma não é elegível ou o tamanho excede `usize`.
pub(crate) fn repacked_bytes(rows: usize, cols: usize) -> Option<usize> {
    if !eligible(rows, cols) {
        return None;
    }
    let blocks = rows / GROUP_ROWS;
    let column_blocks = cols / q4_k::BLOCK_VALUES;
    blocks.checked_mul(column_blocks)?.checked_mul(GROUP_BYTES)
}

/// Repacka os bytes Q4_K de uma matriz `[rows, cols]` para o layout 8×8
/// em série (referência para os testes).
///
/// Retorna `None` quando a forma ou o tamanho dos dados não são compatíveis.
/// O resultado tem exatamente o mesmo tamanho dos dados de entrada.
#[cfg(test)]
pub(crate) fn repack(data: &[u8], rows: usize, cols: usize) -> Option<Vec<u8>> {
    repack_with_pool(data, rows, cols, None)
}

/// Repacka os bytes Q4_K distribuindo os grupos de 8 linhas no `pool`.
///
/// Usa o pool apenas quando o tensor tem pelo menos
/// [`PARALLEL_REPACK_MIN_BYTES`]; sem pool ou em tensores pequenos, executa em
/// série. Cada worker escreve apenas nos seus grupos, então o resultado é
/// idêntico ao de [`repack`].
pub(crate) fn repack_with_pool(
    data: &[u8],
    rows: usize,
    cols: usize,
    pool: Option<&SpinPool>,
) -> Option<Vec<u8>> {
    let total = repacked_bytes(rows, cols)?;
    if data.len() != total {
        return None;
    }
    let column_blocks = cols / q4_k::BLOCK_VALUES;
    let row_bytes = column_blocks * q4_k::BLOCK_BYTES;
    let groups = rows / GROUP_ROWS;
    let group_bytes = column_blocks * GROUP_BYTES;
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
                    let start = (group * GROUP_ROWS + row) * row_bytes + block * q4_k::BLOCK_BYTES;
                    *slot = &data[start..start + q4_k::BLOCK_BYTES];
                }
                let dst_start = block * GROUP_BYTES;
                repack_block(&sources, &mut dst[dst_start..dst_start + GROUP_BYTES]);
            }
        }
    };
    match pool {
        Some(pool) if total >= PARALLEL_REPACK_MIN_BYTES && groups > 1 => {
            pool.for_each_range(groups, fill);
        }
        _ => fill(0..groups),
    }
    Some(output)
}

/// Copia `d`/`dmin` e as escalas/minimos de 8 linhas para um bloco 8×8.
fn repack_d_and_scales(sources: &[&[u8]; GROUP_ROWS], dst: &mut [u8]) {
    for (row, source) in sources.iter().enumerate() {
        dst[row * 2..row * 2 + 2].copy_from_slice(&source[0..2]);
        dst[16 + row * 2..16 + row * 2 + 2].copy_from_slice(&source[2..4]);
    }
    let mut scale = [0u8; GROUP_ROWS];
    let mut min = [0u8; GROUP_ROWS];
    // Primeiros quatro sub-blocos: escalas e mínimos em 6 bits.
    for i in 0..4 {
        for row in 0..GROUP_ROWS {
            scale[row] = sources[row][4 + i] & 63;
            min[row] = sources[row][8 + i] & 63;
        }
        let base = SCALES_OFFSET + i * 12;
        write_scale_chunk(&mut dst[base..base + 12], &scale, &min);
    }
    // Últimos quatro sub-blocos: 4 bits baixos em bytes 8..12 e 2 bits altos
    // espalhados nos bytes 0..4/4..8 da entrada original.
    for i in 0..4 {
        for row in 0..GROUP_ROWS {
            scale[row] = ((sources[row][4 + i] & 192) >> 2) | (sources[row][12 + i] & 15);
            min[row] = ((sources[row][8 + i] & 192) >> 2) | ((sources[row][12 + i] & 240) >> 4);
        }
        let base = SCALES_OFFSET + 48 + i * 12;
        write_scale_chunk(&mut dst[base..base + 12], &scale, &min);
    }
}

/// Empacota 8 escalas e 8 mínimos em 12 bytes, como `make_block_q4_Kx8`.
fn write_scale_chunk(chunk: &mut [u8], scale: &[u8; GROUP_ROWS], min: &[u8; GROUP_ROWS]) {
    for j in 0..4 {
        chunk[j] = (scale[j] & 63) + ((scale[j + 4] & 48) << 2);
        chunk[4 + j] = (min[j] & 63) + ((min[j + 4] & 48) << 2);
        chunk[8 + j] = (scale[j + 4] & 15) + ((min[j + 4] & 15) << 4);
    }
}

/// Repacka um bloco de 8 linhas × 256 colunas para o layout 8×8.
fn repack_block(sources: &[&[u8]; GROUP_ROWS], dst: &mut [u8]) {
    repack_d_and_scales(sources, dst);
    // Intercala os 128 bytes de `qs` de cada linha em pedaços de 8 bytes.
    for index in 0..128 {
        let row = index % GROUP_ROWS;
        let src_offset = 16 + (index / GROUP_ROWS) * 8;
        let dst_offset = QS_OFFSET + index * 8;
        dst[dst_offset..dst_offset + 8].copy_from_slice(&sources[row][src_offset..src_offset + 8]);
    }
}

/// Lê o byte `index` dos `qs` da linha `row` a partir de um bloco repackado.
///
/// Usado apenas por testes e referências para conferir o layout.
#[cfg(test)]
pub(crate) fn packed_qs_byte(block: &[u8], row: usize, index: usize) -> u8 {
    let chunk = index / 8;
    block[QS_OFFSET + chunk * 64 + row * 8 + index % 8]
}

/// Lê a escala e o mínimo do sub-bloco `sub_block` da linha `row`.
///
/// Usado apenas por testes e referências para conferir o layout.
#[cfg(test)]
pub(crate) fn packed_scale_min(block: &[u8], row: usize, sub_block: usize) -> (u8, u8) {
    let chunk = &block[SCALES_OFFSET + sub_block * 12..SCALES_OFFSET + (sub_block + 1) * 12];
    if row < 4 {
        (chunk[row] & 63, chunk[4 + row] & 63)
    } else {
        let r = row - 4;
        let scale = (chunk[8 + r] & 15) | ((chunk[r] >> 6) << 4);
        let min = (chunk[8 + r] >> 4) | ((chunk[4 + r] >> 6) << 4);
        (scale, min)
    }
}

#[cfg(test)]
#[path = "q4_k_8x8_tests.rs"]
mod tests;
