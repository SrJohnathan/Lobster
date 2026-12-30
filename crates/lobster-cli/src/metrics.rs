//! Formatação das métricas de geração exibidas no CLI.

use lobster_llm_runtime::GenerationTimings;

/// Monta a linha curta de prompt e decode com tokens e tok/s.
///
/// Vai para o stderr para não misturar com o texto gerado no stdout.
pub(crate) fn line(timings: &GenerationTimings) -> String {
    format!(
        "prompt: {} tok ({:.2} tok/s) | decode: {} tok ({:.2} tok/s)",
        timings.prompt_tokens,
        timings.prompt_per_second(),
        timings.predicted_tokens,
        timings.predicted_per_second()
    )
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use lobster_llm_runtime::GenerationTimings;

    use super::line;

    #[test]
    fn linha_mostra_tokens_e_taxas() {
        let timings = GenerationTimings::from_durations(
            10,
            Duration::from_millis(500),
            11,
            Duration::from_millis(250),
        );
        assert_eq!(
            line(&timings),
            "prompt: 10 tok (20.00 tok/s) | decode: 11 tok (40.00 tok/s)"
        );
    }
}
