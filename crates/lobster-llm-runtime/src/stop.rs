//! Sequências de parada para geração de texto (stop strings).
//!
//! O runtime gera tokens; esta estrutura auxilia quem decodifica o texto a
//! reter sufixos que ainda podem virar uma sequência de parada e a cortar a
//! saída exatamente antes dela, tanto em streaming quanto de uma vez.

use crate::error::RuntimeError;

/// Conjunto de sequências de parada (até 4, como na API OpenAI).
#[derive(Debug, Clone)]
pub struct StopSequences {
    stops: Vec<String>,
    emitted: usize,
}

impl StopSequences {
    /// Cria o conjunto ignorando strings vazias.
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::InvalidSampling`] se houver mais de 4 sequências.
    pub fn new(stops: impl IntoIterator<Item = String>) -> Result<Self, RuntimeError> {
        let stops: Vec<String> = stops.into_iter().filter(|stop| !stop.is_empty()).collect();
        if stops.len() > 4 {
            return Err(RuntimeError::InvalidSampling(
                "no máximo 4 sequências de parada",
            ));
        }
        Ok(Self { stops, emitted: 0 })
    }

    /// Indica se não há sequências de parada.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    /// Primeiro índice de byte em que alguma sequência de parada começa.
    #[must_use]
    pub fn find(&self, text: &str) -> Option<usize> {
        self.stops.iter().filter_map(|stop| text.find(stop)).min()
    }

    /// Maior sufixo de `text` que é prefixo de alguma sequência de parada.
    fn held_suffix(&self, text: &str) -> usize {
        let mut hold = 0usize;
        for stop in &self.stops {
            let limit = stop.len().min(text.len());
            for len in 1..=limit {
                if stop.is_char_boundary(len) && text.ends_with(&stop[..len]) {
                    hold = hold.max(len);
                }
            }
        }
        hold
    }

    /// Processa o texto completo acumulado até agora.
    ///
    /// Retorna o trecho seguro para emitir (nunca além do início de uma parada)
    /// e `true` quando uma sequência de parada foi encontrada. O texto emitido
    /// é acumulado internamente; chamadas sucessivas são incrementais.
    pub fn process(&mut self, text: &str) -> (String, bool) {
        // Uma decodificação parcial de UTF-8 pode devolver texto vazio ou mais
        // curto que o anterior; não recuar o cursor de saída já emitido.
        if text.len() < self.emitted {
            return (String::new(), false);
        }
        if self.stops.is_empty() {
            let delta = text.get(self.emitted..).unwrap_or_default().to_owned();
            self.emitted = text.len();
            return (delta, false);
        }
        if let Some(index) = self.find(text) {
            let end = index.max(self.emitted);
            let delta = text.get(self.emitted..end).unwrap_or_default().to_owned();
            self.emitted = end;
            return (delta, true);
        }
        let end = text
            .len()
            .saturating_sub(self.held_suffix(text))
            .max(self.emitted);
        let delta = text.get(self.emitted..end).unwrap_or_default().to_owned();
        self.emitted = end;
        (delta, false)
    }

    /// Emite o que ficou retido ao final (quando a geração terminou sem parada).
    pub fn flush(&mut self, text: &str) -> String {
        if self.stops.is_empty() {
            return String::new();
        }
        if let Some(index) = self.find(text) {
            let end = index.max(self.emitted);
            let delta = text.get(self.emitted..end).unwrap_or_default().to_owned();
            self.emitted = end;
            return delta;
        }
        let delta = text.get(self.emitted..).unwrap_or_default().to_owned();
        self.emitted = text.len();
        delta
    }
}

#[cfg(test)]
#[path = "stop_tests.rs"]
mod tests;
