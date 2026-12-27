//! Hash de n-gramas do PLE: escolhe uma linha da tabela por cabeça.
//!
//! O hash roda no host porque precisa de inteiros de 64 bits e xor. Para cada
//! tamanho `n` de 2 até `ngram_size`, ele mistura o token atual com os `n - 1`
//! predecessores:
//!
//! `mixed = xor_{j=0..n-1} ctx[j] * layer_multipliers[j]`,
//! `linha  = mixed % head_vocab_sizes[h] + head_offsets[h]`.
//!
//! `ctx[0]` é o token atual; `ctx[j]` é o predecessor `j` posições atrás. Um
//! EOS (ou um predecessor ausente) reinicia a janela: ele e todos os mais
//! antigos viram EOS, como em `llm_graph_input_qwen4exp_ple` do llama.cpp.

use crate::error::ModelError;

use super::super::config::PleConfig;

/// Calcula a linha da tabela PLE de cada cabeça para um token.
///
/// `prev` guarda os `ngram_size - 1` predecessores, do mais antigo para o mais
/// recente; `None` representa posição antes do início da sequência. `rows`
/// recebe uma linha por cabeça, na ordem das cabeças (`n = 2` primeiro).
///
/// # Errors
///
/// Retorna erro para `prev` com comprimento diferente de `ngram_size - 1`,
/// `rows` com comprimento diferente de `n_heads`, tamanho de n-grama inválido
/// ou linha que não cabe em `u32`.
pub(crate) fn ngram_rows(
    token: u32,
    prev: &[Option<u32>],
    ple: &PleConfig,
    rows: &mut [u32],
) -> Result<(), ModelError> {
    let n_gram = ple.ngram_size;
    if n_gram < 2
        || prev.len() + 1 != n_gram
        || rows.len() != ple.n_heads
        || ple.layer_multipliers.len() < n_gram
    {
        return Err(ModelError::InvalidConfig(
            "janela do hash PLE com dimensão inválida",
        ));
    }
    let mut ctx = vec![0u64; n_gram];
    ctx[0] = u64::from(token);
    let mut cut = false;
    for step in 1..n_gram {
        // `prev` é do mais antigo para o mais recente: o predecessor `step`
        // atrás fica em `prev.len() - step`.
        let older = prev[prev.len() - step];
        cut = cut || older.is_none() || older == Some(ple.eos_token_id);
        ctx[step] = if cut {
            u64::from(ple.eos_token_id)
        } else {
            u64::from(older.unwrap_or(ple.eos_token_id))
        };
    }
    for n in 2..=n_gram {
        let mut mixed = ctx[0]
            .checked_mul(ple.layer_multipliers[0])
            .ok_or(ModelError::InvalidConfig("hash PLE excede u64"))?;
        for (j, &value) in ctx.iter().enumerate().take(n).skip(1) {
            let term = value
                .checked_mul(ple.layer_multipliers[j])
                .ok_or(ModelError::InvalidConfig("hash PLE excede u64"))?;
            mixed ^= term;
        }
        let base = (n - 2)
            .checked_mul(ple.heads_per_ngram)
            .ok_or(ModelError::InvalidConfig("cabeça PLE excede usize"))?;
        for head in 0..ple.heads_per_ngram {
            let index = base + head;
            let vocab = ple.head_vocab_sizes[index];
            let offset = ple.head_offsets[index];
            if vocab == 0 {
                return Err(ModelError::InvalidConfig(
                    "vocabulário por cabeça PLE igual a zero",
                ));
            }
            // O resto cabe em u32 porque as faixas foram limitadas ao intervalo
            // int32 na validação da configuração.
            let row = mixed % vocab + offset;
            rows[index] = u32::try_from(row)
                .map_err(|_| ModelError::InvalidConfig("linha PLE fora do índice u32"))?;
        }
    }
    Ok(())
}

/// Insere o token no histórico, mantendo os `keep` mais recentes.
///
/// O histórico é do mais antigo para o mais recente, como esperado pelo hash.
pub(crate) fn push_token(prev: &mut Vec<Option<u32>>, token: u32, keep: usize) {
    if prev.len() != keep {
        prev.clear();
        prev.resize(keep, None);
    }
    if keep > 1 {
        prev.rotate_left(1);
    }
    if keep > 0 {
        prev[keep - 1] = Some(token);
    }
}
