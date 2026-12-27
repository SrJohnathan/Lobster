//! Validação dos campos variáveis dos metadados `qwen4exp` (RoPE, camadas,
//! SSM e PLE).

use lobster_llm_gguf::{ArrayValue, Metadata, MetadataValue};

use crate::config::{optional_u32, required_u32};
use crate::error::ModelError;

use super::{PleConfig, Qwen4SsmConfig};

/// Limites do hash PLE iguais aos da referência do llama.cpp.
const MAX_PLE_NGRAM: usize = 8;
const MAX_PLE_HEADS: usize = 64;

/// Lê as seções do IMRoPE: 4 inteiros não negativos que somam `rope_dim / 2`.
pub(super) fn rope_sections(m: &Metadata, rope_dim: usize) -> Result<[usize; 4], ModelError> {
    let values = int_array(m, "qwen4exp.rope.dimension_sections")?;
    if values.len() != 4 {
        return Err(ModelError::InvalidConfig(
            "rope.dimension_sections precisa ter 4 seções",
        ));
    }
    let mut sections = [0usize; 4];
    let mut sum = 0usize;
    for (slot, value) in sections.iter_mut().zip(&values) {
        let section = usize::try_from(*value)
            .map_err(|_| ModelError::InvalidConfig("seção de RoPE negativa"))?;
        *slot = section;
        sum = sum
            .checked_add(section)
            .ok_or(ModelError::InvalidConfig("soma das seções excede usize"))?;
    }
    if sum != rope_dim / 2 {
        return Err(ModelError::InvalidConfig(
            "soma das seções de RoPE difere de dimension_count / 2",
        ));
    }
    Ok(sections)
}

/// Lê `recurrent_layers` (array<bool>) ou deriva de `full_attention_interval`.
pub(super) fn recurrent_layers(
    m: &Metadata,
    block_count: usize,
    n_layers: usize,
) -> Result<Vec<bool>, ModelError> {
    match m.get("qwen4exp.attention.recurrent_layers") {
        Some(MetadataValue::Array(ArrayValue::Bool(values))) if values.len() == block_count => {
            Ok(values.clone())
        }
        Some(_) => Err(ModelError::InvalidConfig(
            "attention.recurrent_layers precisa ser array<bool> com block_count elementos",
        )),
        None => {
            let interval =
                optional_u32(m, "qwen4exp.full_attention_interval")?.unwrap_or(4) as usize;
            if interval == 0 {
                return Err(ModelError::InvalidConfig(
                    "full_attention_interval deve ser maior que zero",
                ));
            }
            Ok((0..block_count)
                .map(|layer| layer < n_layers && (layer + 1) % interval != 0)
                .collect())
        }
    }
}

/// Lê `compress_ratios` e valida razão comum maior que 1 nas camadas QSA.
pub(super) fn compress_ratios(
    m: &Metadata,
    recurrent: &[bool],
    n_layers: usize,
    block_count: usize,
) -> Result<(Vec<usize>, usize), ModelError> {
    let raw = int_array(m, "qwen4exp.attention.compress_ratios")?;
    if raw.len() != block_count {
        return Err(ModelError::InvalidConfig(
            "attention.compress_ratios com comprimento diferente de block_count",
        ));
    }
    let mut ratios = Vec::with_capacity(block_count);
    let mut common = 0usize;
    for (layer, &value) in raw.iter().enumerate() {
        let ratio = usize::try_from(value)
            .map_err(|_| ModelError::InvalidConfig("compress_ratio negativo"))?;
        if ratio != 0 {
            if recurrent[layer] {
                return Err(ModelError::InvalidConfig(
                    "compress_ratio presente em camada linear",
                ));
            }
            if common == 0 {
                common = ratio;
            } else if ratio != common {
                return Err(ModelError::InvalidConfig(
                    "camadas QSA com compress_ratio diferente",
                ));
            }
        } else if !recurrent[layer] && layer < n_layers {
            return Err(ModelError::InvalidConfig(
                "camada de atenção completa sem compress_ratio",
            ));
        }
        ratios.push(ratio);
    }
    if common <= 1 {
        return Err(ModelError::InvalidConfig(
            "compress_ratio QSA precisa ser maior que 1",
        ));
    }
    Ok((ratios, common))
}

/// Lê e valida os parâmetros da atenção linear (delta net).
pub(super) fn ssm_config(m: &Metadata) -> Result<Qwen4SsmConfig, ModelError> {
    let conv_kernel = required_u32(m, "qwen4exp.ssm.conv_kernel")? as usize;
    let state_size = required_u32(m, "qwen4exp.ssm.state_size")? as usize;
    let group_count = required_u32(m, "qwen4exp.ssm.group_count")? as usize;
    let time_step_rank = required_u32(m, "qwen4exp.ssm.time_step_rank")? as usize;
    let inner_size = required_u32(m, "qwen4exp.ssm.inner_size")? as usize;
    if conv_kernel == 0
        || state_size == 0
        || group_count == 0
        || time_step_rank == 0
        || inner_size == 0
        || time_step_rank % group_count != 0
        || state_size.checked_mul(time_step_rank) != Some(inner_size)
    {
        return Err(ModelError::InvalidConfig("parâmetros SSM inválidos"));
    }
    Ok(Qwen4SsmConfig {
        conv_kernel,
        state_size,
        group_count,
        time_step_rank,
        inner_size,
    })
}

/// Lê o bloco PLE opcional e valida a camada e as faixas de linhas das cabeças.
pub(super) fn ple_config(
    m: &Metadata,
    n_embd: usize,
    block_count: usize,
    recurrent: &[bool],
) -> Result<Option<PleConfig>, ModelError> {
    let layers = match m.get("qwen4exp.ple.layers") {
        None => return Ok(None),
        Some(MetadataValue::Array(ArrayValue::I32(values))) => values.clone(),
        Some(MetadataValue::Array(ArrayValue::U32(values))) => values
            .iter()
            .map(|&value| {
                i32::try_from(value)
                    .map_err(|_| ModelError::InvalidConfig("camada PLE fora do int32"))
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => {
            return Err(ModelError::InvalidMetadataType {
                key: "qwen4exp.ple.layers",
                expected: "array<int32>",
            });
        }
    };
    if layers.is_empty() {
        return Ok(None);
    }
    if layers.len() != 1 {
        return Err(ModelError::InvalidConfig("PLE suporta apenas uma camada"));
    }
    let layer =
        usize::try_from(layers[0]).map_err(|_| ModelError::InvalidConfig("camada PLE negativa"))?;
    if layer >= block_count {
        return Err(ModelError::InvalidConfig("camada PLE fora do intervalo"));
    }
    if !recurrent[layer] {
        return Err(ModelError::InvalidConfig(
            "camada PLE precisa ser de atenção linear",
        ));
    }
    let ngram_size = required_u32(m, "qwen4exp.ple.ngram_size")? as usize;
    let heads_per_ngram = required_u32(m, "qwen4exp.ple.heads_per_ngram")? as usize;
    let conv_kernel = required_u32(m, "qwen4exp.ple.conv_kernel")? as usize;
    let eos_token_id = required_u32(m, "qwen4exp.ple.eos_token_id")?;
    let image_token_id = optional_u32(m, "qwen4exp.ple.image_token_id")?;
    let head_dim = required_u32(m, "qwen4exp.embedding_length_per_layer_input")? as usize;
    if !(2..=MAX_PLE_NGRAM).contains(&ngram_size)
        || heads_per_ngram == 0
        || conv_kernel == 0
        || head_dim == 0
    {
        return Err(ModelError::InvalidConfig("parâmetros PLE inválidos"));
    }
    let n_heads = (ngram_size - 1)
        .checked_mul(heads_per_ngram)
        .filter(|&count| count > 0 && count <= MAX_PLE_HEADS)
        .ok_or(ModelError::InvalidConfig(
            "quantidade de cabeças PLE inválida",
        ))?;
    if head_dim.checked_mul(n_heads) != Some(n_embd) {
        return Err(ModelError::InvalidConfig(
            "PLE: n_heads * head_dim difere de embedding_length",
        ));
    }
    let layer_multipliers = u64_array(m, "qwen4exp.ple.layer_multipliers")?;
    let head_offsets = u64_array(m, "qwen4exp.ple.head_offsets")?;
    let head_vocab_sizes = u64_array(m, "qwen4exp.ple.head_vocab_sizes")?;
    if layer_multipliers.len() < ngram_size
        || head_offsets.len() < n_heads
        || head_vocab_sizes.len() < n_heads
    {
        return Err(ModelError::InvalidConfig(
            "arrays do hash PLE com menos entradas que o necessário",
        ));
    }
    let layer_multipliers = layer_multipliers[..ngram_size].to_vec();
    let head_offsets = head_offsets[..n_heads].to_vec();
    let head_vocab_sizes = head_vocab_sizes[..n_heads].to_vec();
    validate_ple_ranges(&head_offsets, &head_vocab_sizes)?;
    Ok(Some(PleConfig {
        layer,
        ngram_size,
        heads_per_ngram,
        n_heads,
        head_dim,
        conv_kernel,
        eos_token_id,
        image_token_id,
        layer_multipliers,
        head_offsets,
        head_vocab_sizes,
    }))
}

// Rejeita faixas PLE que não cabem no índice int32 ou se sobrepõem.
fn validate_ple_ranges(offsets: &[u64], sizes: &[u64]) -> Result<(), ModelError> {
    let limit = i64::from(i32::MAX) as u64;
    for (&offset, &size) in offsets.iter().zip(sizes) {
        let end = offset
            .checked_add(size)
            .ok_or(ModelError::InvalidConfig("faixa PLE excede u64"))?;
        if size == 0 || offset > limit || size > limit || end > limit {
            return Err(ModelError::InvalidConfig(
                "faixa de linhas PLE fora do índice int32",
            ));
        }
    }
    for a in 0..offsets.len() {
        for b in a + 1..offsets.len() {
            let (start_a, end_a) = (offsets[a], offsets[a] + sizes[a]);
            let (start_b, end_b) = (offsets[b], offsets[b] + sizes[b]);
            if start_a < end_b && start_b < end_a {
                return Err(ModelError::InvalidConfig(
                    "faixas de linhas PLE se sobrepõem",
                ));
            }
        }
    }
    Ok(())
}

// Lê um array de inteiros com sinal (`int32` ou `uint32`) como `i64`.
fn int_array(m: &Metadata, key: &'static str) -> Result<Vec<i64>, ModelError> {
    match m.get(key) {
        Some(MetadataValue::Array(ArrayValue::I32(values))) => {
            Ok(values.iter().map(|&value| i64::from(value)).collect())
        }
        Some(MetadataValue::Array(ArrayValue::U32(values))) => {
            Ok(values.iter().map(|&value| i64::from(value)).collect())
        }
        None => Err(ModelError::MissingMetadata(key)),
        Some(_) => Err(ModelError::InvalidMetadataType {
            key,
            expected: "array<int32>",
        }),
    }
}

// Lê um array de inteiros sem sinal (`uint64`, `uint32` ou `int32` >= 0).
fn u64_array(m: &Metadata, key: &'static str) -> Result<Vec<u64>, ModelError> {
    match m.get(key) {
        Some(MetadataValue::Array(ArrayValue::U64(values))) => Ok(values.clone()),
        Some(MetadataValue::Array(ArrayValue::U32(values))) => {
            Ok(values.iter().map(|&value| u64::from(value)).collect())
        }
        Some(MetadataValue::Array(ArrayValue::I32(values))) => values
            .iter()
            .map(|&value| {
                u64::try_from(value)
                    .map_err(|_| ModelError::InvalidConfig("valor negativo em array PLE"))
            })
            .collect(),
        None => Err(ModelError::MissingMetadata(key)),
        Some(_) => Err(ModelError::InvalidMetadataType {
            key,
            expected: "array<uint64>",
        }),
    }
}
