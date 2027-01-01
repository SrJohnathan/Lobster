//! Helpers compartilhados de parsing de opções numéricas e de amostragem.

use std::path::Path;

use lobster_llm_gguf::GgufSet;
use lobster_llm_runtime::{BackendKind, KvCacheDtype, Runtime, SamplingParams};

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

/// Lê o tipo de armazenamento do KV cache (`f32`, `q8_0` ou `q4_0`).
pub(crate) fn parse_kv_dtype(flag: &str, value: Option<&String>) -> Result<KvCacheDtype, String> {
    let value = value.ok_or_else(|| format!("{flag} exige f32, q8_0 ou q4_0"))?;
    KvCacheDtype::parse(value).map_err(|err| format!("valor inválido para {flag}: {err}"))
}

/// Valida tamanhos de lote opcionais antes de abrir o modelo.
///
/// Rejeita zero e lote lógico menor que o micro-lote, como o llama.cpp.
pub(crate) fn validate_batch_sizes(
    batch: Option<usize>,
    ubatch: Option<usize>,
) -> Result<(), String> {
    if batch == Some(0) {
        return Err("--batch precisa ser maior que zero".to_owned());
    }
    if ubatch == Some(0) {
        return Err("--ubatch precisa ser maior que zero".to_owned());
    }
    if let (Some(batch), Some(ubatch)) = (batch, ubatch)
        && batch < ubatch
    {
        return Err("--batch precisa ser maior ou igual a --ubatch".to_owned());
    }
    Ok(())
}

/// Valida o número de tokens candidatos por rodada MTP.
pub(crate) fn validate_mtp_drafts(drafts: usize) -> Result<(), String> {
    if !(1..=16).contains(&drafts) {
        return Err("--mtp-draft precisa estar entre 1 e 16".to_owned());
    }
    Ok(())
}

/// Lê um caminho de opção (`--mtp-file ARQ`).
pub(crate) fn parse_path(flag: &str, value: Option<&String>) -> Result<std::path::PathBuf, String> {
    let value = value.ok_or_else(|| format!("{flag} exige um caminho"))?;
    Ok(std::path::PathBuf::from(value))
}

/// Abre o runtime de um conjunto GGUF já aberto, com o bloco MTP lido de um
/// arquivo separado quando `--mtp-file` é informado.
pub(crate) fn open_runtime(
    set: &GgufSet,
    mtp_file: Option<&Path>,
    backend: BackendKind,
    threads: usize,
    vulkan_cache_bytes: Option<u64>,
) -> Result<Runtime, String> {
    let mtp_set = mtp_file
        .map(GgufSet::open)
        .transpose()
        .map_err(|err| err.to_string())?;
    Runtime::from_gguf_set_with_backend_and_mtp_and_cache_budget(
        set,
        backend,
        threads,
        mtp_set.as_ref(),
        vulkan_cache_bytes,
    )
    .map_err(|err| err.to_string())
}

/// Aplica lote (`-b`/`-ub`) e tipos de KV ao runtime recém-aberto.
///
/// Deve ser chamado antes de criar sessões; opções ausentes mantêm os
/// padrões do modelo/runtime.
pub(crate) fn apply_batch_and_kv(
    runtime: &mut Runtime,
    batch: Option<usize>,
    ubatch: Option<usize>,
    cache_type_k: Option<KvCacheDtype>,
    cache_type_v: Option<KvCacheDtype>,
    mtp_drafts: Option<usize>,
) -> Result<(), String> {
    if batch.is_some() || ubatch.is_some() {
        runtime
            .set_batch_sizes(batch, ubatch)
            .map_err(|err| err.to_string())?;
    }
    if cache_type_k.is_some() || cache_type_v.is_some() {
        runtime
            .set_kv_cache_dtypes(cache_type_k, cache_type_v)
            .map_err(|err| err.to_string())?;
    }
    if let Some(drafts) = mtp_drafts {
        runtime
            .set_mtp_drafts(drafts)
            .map_err(|err| err.to_string())?;
    }
    Ok(())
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
