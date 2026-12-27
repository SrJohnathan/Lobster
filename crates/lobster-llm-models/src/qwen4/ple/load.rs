//! Carga e validação dos pesos da camada PLE.

use lobster_llm_gguf::GgufSet;

use super::super::config::{PleConfig, Qwen4Config};
use super::PleLayer;
use crate::error::ModelError;
use crate::weights::{load_bf16_compact, load_tensor};

/// Nome do tensor da tabela PLE compartilhada (no segundo shard no modelo real).
pub(super) const TABLE_NAME: &str = "per_layer_token_embd.weight";

impl PleLayer {
    /// Carrega e valida os pesos da camada PLE informada pela configuração.
    ///
    /// `layer` precisa ser a camada PLE declarada. Lê `ple_key` e `ple_value`
    /// (BF16 compactado para F16 quando possível), `ple_norm_key`,
    /// `ple_norm_query`, `ple_norm_conv`, `ple_conv1d` e a tabela
    /// `per_layer_token_embd.weight` (sem cópia dos bytes quantizados).
    ///
    /// # Errors
    ///
    /// Retorna erro para camada diferente da declarada, tensor ausente, forma
    /// divergente, tipo não suportado ou tabela com menos linhas que as faixas
    /// das cabeças exigem.
    pub fn load(set: &GgufSet, config: &Qwen4Config, layer: usize) -> Result<Self, ModelError> {
        let ple = match &config.ple {
            Some(ple) if ple.layer == layer => ple.clone(),
            Some(_) => {
                return Err(ModelError::InvalidConfig(
                    "camada informada não é a camada PLE do modelo",
                ));
            }
            None => return Err(ModelError::InvalidConfig("modelo sem camada PLE")),
        };
        let hc = config.hc_count;
        let hc_dim = hc
            .checked_mul(config.n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão PLE excede usize"))?;
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let key = load_bf16_compact(set, &name("ple_key.weight"), &[hc_dim, config.n_embd])?;
        let value = load_bf16_compact(
            set,
            &name("ple_value.weight"),
            &[config.n_embd, config.n_embd],
        )?;
        let norm_key = load_gamma(set, &name("ple_norm_key.weight"), hc, config.n_embd)?;
        let norm_query = load_gamma(set, &name("ple_norm_query.weight"), hc, config.n_embd)?;
        let norm_conv = load_gamma(set, &name("ple_norm_conv.weight"), hc, config.n_embd)?;
        // O kernel da conv vem como `[kern, hc_dim]` ou `[kern, 1, hc_dim]`.
        let conv_name = name("ple_conv1d.weight");
        let conv_dims = set
            .find_tensor(&conv_name)
            .map(|(_, info)| info.dims().len())
            .ok_or_else(|| ModelError::MissingTensor(conv_name.clone()))?;
        let conv_expected = if conv_dims == 3 {
            vec![hc_dim, 1, ple.conv_kernel]
        } else {
            vec![hc_dim, ple.conv_kernel]
        };
        let conv1d = load_tensor(set, &conv_name, &conv_expected)?.to_f32();
        let rows = table_rows(set, &ple)?;
        let table = load_tensor(set, TABLE_NAME, &[rows, ple.head_dim])?;
        Self::new(
            layer, config, ple, table, key, value, norm_key, norm_query, norm_conv, conv1d,
        )
    }
}

// Carrega uma gama agrupada, aceitando `[hc * n_embd]` ou `[n_embd, hc]`.
fn load_gamma(set: &GgufSet, name: &str, hc: usize, n_embd: usize) -> Result<Vec<f32>, ModelError> {
    let hc_dim = hc
        .checked_mul(n_embd)
        .ok_or(ModelError::InvalidConfig("dimensão PLE excede usize"))?;
    let rank = set
        .find_tensor(name)
        .map(|(_, info)| info.dims().len())
        .ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
    let expected = if rank == 2 {
        vec![hc, n_embd]
    } else {
        vec![hc_dim]
    };
    Ok(load_tensor(set, name, &expected)?.to_f32())
}

// Lê a quantidade de linhas da tabela PLE e confere as faixas das cabeças.
fn table_rows(set: &GgufSet, ple: &PleConfig) -> Result<usize, ModelError> {
    let info = set
        .find_tensor(TABLE_NAME)
        .map(|(_, info)| info)
        .ok_or_else(|| ModelError::MissingTensor(TABLE_NAME.to_owned()))?;
    let dims = info.dims();
    if dims.len() != 2 {
        return Err(ModelError::InvalidConfig(
            "tabela PLE precisa ter duas dimensões",
        ));
    }
    let head_dim = usize::try_from(dims[0])
        .map_err(|_| ModelError::InvalidConfig("linha da tabela PLE excede usize"))?;
    let rows = usize::try_from(dims[1])
        .map_err(|_| ModelError::InvalidConfig("tabela PLE excede usize"))?;
    if head_dim != ple.head_dim {
        return Err(ModelError::InvalidConfig(
            "largura da linha da tabela PLE difere de head_dim",
        ));
    }
    let mut required = 0usize;
    for (&offset, &size) in ple.head_offsets.iter().zip(&ple.head_vocab_sizes) {
        let end = offset
            .checked_add(size)
            .ok_or(ModelError::InvalidConfig("faixa PLE excede u64"))?;
        let end = usize::try_from(end)
            .map_err(|_| ModelError::InvalidConfig("faixa PLE excede usize"))?;
        required = required.max(end);
    }
    if rows < required {
        return Err(ModelError::InvalidConfig(
            "tabela PLE com menos linhas que as faixas das cabeças",
        ));
    }
    Ok(rows)
}
