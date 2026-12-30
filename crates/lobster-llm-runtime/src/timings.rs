//! Medição de tempo e taxa da geração (prompt e decode).

use std::time::{Duration, Instant};

/// Tempos e contagens de uma geração.
///
/// `prompt_ms` vai do início do processamento do prompt até o primeiro token
/// ficar pronto: inclui codificação de imagem, prefill e a amostragem do
/// primeiro token. `predicted_ms` cobre os passos de decode entre o primeiro e
/// o último token; por isso a taxa de decode divide `predicted_tokens - 1`
/// passos por esse intervalo. Com menos de dois tokens não há intervalo de
/// decode mensurável e a taxa fica zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerationTimings {
    /// Tokens do prompt (texto e, quando houver, imagem).
    pub prompt_tokens: usize,
    /// Milissegundos até o primeiro token ficar pronto.
    pub prompt_ms: f64,
    /// Tokens gerados, incluindo o primeiro.
    pub predicted_tokens: usize,
    /// Milissegundos de decode entre o primeiro e o último token.
    pub predicted_ms: f64,
}

impl GenerationTimings {
    /// Constrói a medição a partir de contagens e durações já medidas.
    #[must_use]
    pub fn from_durations(
        prompt_tokens: usize,
        prompt: Duration,
        predicted_tokens: usize,
        predicted: Duration,
    ) -> Self {
        Self {
            prompt_tokens,
            prompt_ms: prompt.as_secs_f64() * 1000.0,
            predicted_tokens,
            predicted_ms: predicted.as_secs_f64() * 1000.0,
        }
    }

    /// Taxa de processamento do prompt em tokens por segundo.
    ///
    /// Retorna zero quando não há tokens ou tempo medido.
    #[must_use]
    pub fn prompt_per_second(&self) -> f64 {
        rate(self.prompt_tokens, self.prompt_ms / 1000.0)
    }

    /// Taxa de decode em tokens por segundo.
    ///
    /// Conta os passos entre o primeiro e o último token; retorna zero com
    /// menos de dois tokens ou tempo não positivo.
    #[must_use]
    pub fn predicted_per_second(&self) -> f64 {
        rate(
            self.predicted_tokens.saturating_sub(1),
            self.predicted_ms / 1000.0,
        )
    }
}

// Tokens por segundo; devolve zero para contagem ou tempo nulos.
fn rate(count: usize, seconds: f64) -> f64 {
    if count == 0 || seconds <= 0.0 {
        0.0
    } else {
        count as f64 / seconds
    }
}

/// Relógio que marca o início do prompt, o primeiro token e o último token.
///
/// Deve ser iniciado antes do prefill (ou da preparação multimodal). Cada
/// token emitido chama [`on_token`](Self::on_token). O primeiro token fecha a
/// fase de prompt; o intervalo até o último mede o decode.
pub struct GenerationTimer {
    started: Instant,
    first_token: Option<Instant>,
    last_token: Option<Instant>,
}

impl GenerationTimer {
    /// Inicia a contagem.
    #[must_use]
    pub fn start() -> Self {
        Self {
            started: Instant::now(),
            first_token: None,
            last_token: None,
        }
    }

    /// Marca a emissão de um token (o primeiro define o fim do prompt).
    pub fn on_token(&mut self) {
        let now = Instant::now();
        if self.first_token.is_none() {
            self.first_token = Some(now);
        }
        self.last_token = Some(now);
    }

    /// Fecha a medição com as contagens de tokens do prompt e da geração.
    ///
    /// Sem tokens emitidos, o tempo até agora conta como prompt e o decode
    /// fica zero.
    #[must_use]
    pub fn finish(self, prompt_tokens: usize, predicted_tokens: usize) -> GenerationTimings {
        let end = self.last_token.unwrap_or_else(Instant::now);
        let first = self.first_token.unwrap_or(end);
        let prompt = first.saturating_duration_since(self.started);
        let predicted = if predicted_tokens >= 2 {
            end.saturating_duration_since(first)
        } else {
            Duration::ZERO
        };
        GenerationTimings::from_durations(prompt_tokens, prompt, predicted_tokens, predicted)
    }
}

#[cfg(test)]
#[path = "timings_tests.rs"]
mod tests;
