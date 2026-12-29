//! Helpers compartilhados de parsing de opções numéricas e de amostragem.

use lobster_llm_runtime::{BackendKind, SamplingParams};

/// Lê o backend concreto da opção atual (`cpu`, `vulkan` ou `wgpu`).
pub(crate) fn parse_backend(flag: &str, value: Option<&String>) -> Result<BackendKind, String> {
    let value = value.ok_or_else(|| format!("{flag} exige cpu, vulkan ou wgpu"))?;
    value
        .parse::<BackendKind>()
        .map_err(|err| format!("valor inválido para {flag}: {err}"))
}

/// Lê um inteiro sem sinal da opção atual.
pub(crate) fn parse_usize(flag: &str, value: Option<&String>) -> Result<usize, String> {
    let value = value.ok_or_else(|| format!("{flag} exige um valor inteiro"))?;
    value
        .parse::<usize>()
        .map_err(|_| format!("valor inválido para {flag}: {value}"))
}

/// Lê um `f32` da opção atual.
pub(crate) fn parse_f32(flag: &str, value: Option<&String>) -> Result<f32, String> {
    let value = value.ok_or_else(|| format!("{flag} exige um valor numérico"))?;
    value
        .parse::<f32>()
        .map_err(|_| format!("valor inválido para {flag}: {value}"))
}

/// Lê um inteiro de 64 bits sem sinal da opção atual.
pub(crate) fn parse_u64(flag: &str, value: Option<&String>) -> Result<u64, String> {
    let value = value.ok_or_else(|| format!("{flag} exige um valor inteiro"))?;
    value
        .parse::<u64>()
        .map_err(|_| format!("valor inválido para {flag}: {value}"))
}

/// Lê o orçamento do cache de pesos Vulkan em MiB e devolve em bytes.
///
/// Rejeita zero e valores que multiplicados por 1 MiB não cabem em `u64`.
pub(crate) fn parse_vulkan_cache_mb(
    flag: &str,
    value: Option<&String>,
) -> Result<Option<u64>, String> {
    let mb = parse_u64(flag, value)?;
    if mb == 0 {
        return Err(format!("{flag} precisa ser maior que zero"));
    }
    let bytes = mb
        .checked_mul(1 << 20)
        .ok_or_else(|| format!("{flag}: valor grande demais"))?;
    Ok(Some(bytes))
}

/// Aplica uma opção de amostragem reconhecida em `sampling`.
///
/// Retorna `Ok(true)` quando a opção pertence à amostragem (e foi aplicada) ou
/// `Ok(false)` quando não é uma opção de amostragem.
pub(crate) fn apply_sampling(
    flag: &str,
    value: Option<&String>,
    sampling: &mut SamplingParams,
) -> Result<bool, String> {
    match flag {
        "--temp" => sampling.temperature = parse_f32(flag, value)?,
        "--top-k" => sampling.top_k = parse_usize(flag, value)?,
        "--top-p" => sampling.top_p = parse_f32(flag, value)?,
        "--min-p" => sampling.min_p = parse_f32(flag, value)?,
        "--repeat-penalty" => sampling.repetition_penalty = parse_f32(flag, value)?,
        "--frequency-penalty" => sampling.frequency_penalty = parse_f32(flag, value)?,
        "--presence-penalty" => sampling.presence_penalty = parse_f32(flag, value)?,
        "--repeat-last-n" => sampling.repeat_last_n = parse_usize(flag, value)?,
        "--seed" => sampling.seed = parse_u64(flag, value)?,
        _ => return Ok(false),
    }
    Ok(true)
}
