//! Objeto `timings` do chunk final do SSE (mesmos nomes do llama-server).

use lobster_llm_runtime::GenerationTimings;
use serde_json::{Value, json};

/// Monta `timings` com contagens, tempos e taxas de prompt e decode.
///
/// Os nomes seguem a convenção do llama-server: `prompt_n`, `prompt_ms`,
/// `prompt_per_second`, `predicted_n`, `predicted_ms` e `predicted_per_second`.
pub(crate) fn timings_json(timings: &GenerationTimings) -> Value {
    json!({
        "prompt_n": timings.prompt_tokens,
        "prompt_ms": timings.prompt_ms,
        "prompt_per_second": timings.prompt_per_second(),
        "predicted_n": timings.predicted_tokens,
        "predicted_ms": timings.predicted_ms,
        "predicted_per_second": timings.predicted_per_second(),
    })
}

#[cfg(test)]
#[path = "timings_tests.rs"]
mod tests;
