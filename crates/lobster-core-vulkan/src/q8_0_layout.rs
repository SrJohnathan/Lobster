//! Layout de planos dos pesos Q8_0 no dispositivo.
//!
//! O bloco Q8_0 bruto (`[d: f16][qs: 32 i8]`, 34 bytes) guarda os 32 quants de
//! um bloco contíguos, com passo de 34 bytes entre blocos consecutivos da
//! linha. No kernel `mat_mul_q8_0` cada thread do grupo de trabalho lê um
//! bloco: com o layout bruto as 32 threads leem palavras a 34 bytes de
//! distância (cada instrução toca ~32 setores de 32 bytes para usar 4 bytes
//! por thread). Este módulo reempacota cada linha em planos de palavra: para
//! cada palavra `k` (4 quants), as `chunks` palavras da linha ficam contíguas,
//! e as escalas F16 ficam num plano final com duas por palavra de 32 bits.
//!
//! Layout da linha (com `chunks = colunas / 32` e passo alinhado a 4 bytes):
//!
//! - palavras: `palavra[k * chunks + chunk]` em `base + 4 * (k * chunks + chunk)`
//!   para `k` em `0..8` (os quatro quants `4k..4k+3` do bloco `chunk` em
//!   little-endian, na mesma ordem do bloco bruto);
//! - escalas: `u16` `chunk` em `base + 32 * chunks + 2 * chunk` (duas por
//!   palavra; a de índice par nos 16 bits baixos);
//! - preenchimento até o passo ser múltiplo de 4 bytes (só ocorre com
//!   `chunks` ímpar).
//!
//! O tamanho total é praticamente o mesmo do bruto (só o alinhamento do passo
//! quando `chunks` é ímpar), então o cache de pesos não cresce.

/// Valores por bloco Q8_0.
pub(crate) const BLOCK_VALUES: usize = 32;
/// Bytes por bloco Q8_0 no peso bruto (escala F16 + 32 quants).
pub(crate) const BLOCK_BYTES: usize = 34;
/// Palavras de 32 bits por bloco (os 32 quants assinados).
pub(crate) const WORDS_PER_BLOCK: usize = 8;

/// Passo da linha em bytes no layout de planos (múltiplo de 4).
#[must_use]
pub(crate) fn row_stride_bytes(chunks: usize) -> usize {
    let raw = chunks * BLOCK_BYTES;
    raw.next_multiple_of(4)
}

/// Tamanho total em bytes do peso Q8_0 empacotado em planos.
///
/// Retorna `None` quando o tamanho excede `usize`.
#[must_use]
pub(crate) fn packed_bytes(rows: usize, chunks: usize) -> Option<usize> {
    rows.checked_mul(row_stride_bytes(chunks))
}

/// Reempacota um peso Q8_0 bruto `[linhas, colunas]` no layout de planos.
///
/// `raw` precisa ter exatamente `linhas * chunks * 34` bytes; qualquer outro
/// tamanho é rejeitado com `None`. O vetor devolvido tem
/// [`packed_bytes`] bytes e é determinístico (o preenchimento é zero).
#[must_use]
pub(crate) fn pack(raw: &[u8], rows: usize, chunks: usize) -> Option<Vec<u8>> {
    let stride = row_stride_bytes(chunks);
    let total = packed_bytes(rows, chunks)?;
    if raw.len() != rows.checked_mul(chunks.checked_mul(BLOCK_BYTES)?)? {
        return None;
    }
    let mut out = vec![0u8; total];
    let words_plane = chunks * WORDS_PER_BLOCK * 4;
    for row in 0..rows {
        let src = &raw[row * chunks * BLOCK_BYTES..][..chunks * BLOCK_BYTES];
        let dst = &mut out[row * stride..][..stride];
        for chunk in 0..chunks {
            let block = &src[chunk * BLOCK_BYTES..][..BLOCK_BYTES];
            dst[words_plane + chunk * 2..words_plane + chunk * 2 + 2].copy_from_slice(&block[..2]);
            for k in 0..WORDS_PER_BLOCK {
                let at = (k * chunks + chunk) * 4;
                dst[at..at + 4].copy_from_slice(&block[2 + k * 4..][..4]);
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Monta um peso bruto sintético com valores distinguíveis por bloco.
    fn raw_weight(rows: usize, chunks: usize) -> Vec<u8> {
        let mut raw = vec![0u8; rows * chunks * BLOCK_BYTES];
        for row in 0..rows {
            for chunk in 0..chunks {
                let base = (row * chunks + chunk) * BLOCK_BYTES;
                raw[base] = (chunk as u8).wrapping_mul(7).wrapping_add(1);
                raw[base + 1] = (row as u8).wrapping_mul(5).wrapping_add(3);
                for i in 0..32 {
                    raw[base + 2 + i] = ((row * 31 + chunk * 17 + i) & 0xff) as u8;
                }
            }
        }
        raw
    }

    #[test]
    fn passo_alinhado_e_tamanho_preservado_para_blocos_pares() {
        assert_eq!(row_stride_bytes(64), 64 * 34);
        assert_eq!(row_stride_bytes(2), 2 * 34);
        // `chunks` ímpar: passo sobe para o próximo múltiplo de 4.
        assert_eq!(row_stride_bytes(3), 3 * 34 + 2);
        assert_eq!(packed_bytes(10, 64), Some(10 * 64 * 34));
    }

    #[test]
    fn planos_guardam_palavras_e_escalas_na_ordem_esperada() {
        let (rows, chunks) = (3usize, 2usize);
        let raw = raw_weight(rows, chunks);
        let packed = pack(&raw, rows, chunks).expect("tamanho válido");
        assert_eq!(packed.len(), rows * row_stride_bytes(chunks));
        let stride = row_stride_bytes(chunks);
        let words_plane = chunks * WORDS_PER_BLOCK * 4;
        for row in 0..rows {
            let dst = &packed[row * stride..][..stride];
            for chunk in 0..chunks {
                let block = &raw[(row * chunks + chunk) * BLOCK_BYTES..][..BLOCK_BYTES];
                assert_eq!(
                    &dst[words_plane + chunk * 2..words_plane + chunk * 2 + 2],
                    &block[..2]
                );
                for k in 0..WORDS_PER_BLOCK {
                    let at = (k * chunks + chunk) * 4;
                    assert_eq!(&dst[at..at + 4], &block[2 + k * 4..][..4]);
                }
            }
        }
    }

    #[test]
    fn preenchimento_de_blocos_impares_e_zero() {
        let (rows, chunks) = (2usize, 3usize);
        let raw = raw_weight(rows, chunks);
        let packed = pack(&raw, rows, chunks).expect("tamanho válido");
        let stride = row_stride_bytes(chunks);
        assert_eq!(stride % 4, 0);
        for row in 0..rows {
            let tail =
                &packed[row * stride + chunks * BLOCK_BYTES..][..stride - chunks * BLOCK_BYTES];
            assert!(tail.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn tamanho_bruto_errado_e_rejeitado() {
        let raw = vec![0u8; 2 * 34 - 1];
        assert!(pack(&raw, 1, 2).is_none());
    }
}
