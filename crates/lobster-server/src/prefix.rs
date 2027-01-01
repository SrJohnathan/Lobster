//! Cache de prefixo de prompt entre requisições de chat.
//!
//! Guarda a última sessão de texto já pré-preenchida, os tokens do prompt e o
//! instantâneo do prefixo. Quando o próximo prompt começa por esses mesmos
//! tokens (um novo turno do mesmo chat), o servidor restaura a sessão ao fim do
//! prompt anterior e processa apenas o sufixo.

use std::sync::Mutex;

use lobster_llm_runtime::{Session, SessionPrefix};

/// Sessão retirada do cache para reutilizar o prefixo.
pub(crate) struct MatchedPrefix {
    /// Sessão já existente, ainda com o estado do último turno.
    pub(crate) session: Session,
    /// Instantâneo do fim do prompt anterior.
    pub(crate) snapshot: SessionPrefix,
    /// Quantidade de tokens do prefixo já processado.
    pub(crate) prefix_len: usize,
}

// O prompt guardado precisa ser prefixo estrito do novo prompt: assim o
// sufixo tem ao menos um token e o instantâneo do fim do prompt anterior é o
// ponto exato de retomada.
fn is_prefix_extension(cached: &[u32], tokens: &[u32]) -> bool {
    !cached.is_empty() && cached.len() < tokens.len() && tokens.starts_with(cached)
}

/// Uma entrada de prefixo: tokens do prompt anterior e a sessão correspondente.
struct PrefixEntry {
    tokens: Vec<u32>,
    session: Session,
    snapshot: SessionPrefix,
}

/// Cache com no máximo uma sessão de prefixo (a do último turno de texto).
pub(crate) struct PrefixCache {
    inner: Mutex<Option<PrefixEntry>>,
}

impl PrefixCache {
    /// Cria um cache vazio.
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(None),
        }
    }

    /// Retira a entrada quando `tokens` tem o prompt guardado como prefixo
    /// próprio (e há pelo menos um token novo para processar).
    ///
    /// A entrada fica ausente enquanto a requisição que a retirou não devolve
    /// uma nova versão por [`store`](Self::store); outras requisições seguem
    /// com sessão nova até lá.
    pub(crate) fn take_matching(&self, tokens: &[u32]) -> Option<MatchedPrefix> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let matches = guard
            .as_ref()
            .is_some_and(|entry| is_prefix_extension(&entry.tokens, tokens));
        if !matches {
            return None;
        }
        let entry = guard.take()?;
        Some(MatchedPrefix {
            session: entry.session,
            snapshot: entry.snapshot,
            prefix_len: entry.tokens.len(),
        })
    }

    /// Guarda a sessão e o instantâneo do fim do prompt para o próximo turno.
    pub(crate) fn store(&self, tokens: Vec<u32>, session: Session, snapshot: SessionPrefix) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(PrefixEntry {
            tokens,
            session,
            snapshot,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn so_reusa_quando_o_prompt_anterior_e_prefixo_do_novo() {
        let cached = [1u32, 2, 3, 4];
        assert!(is_prefix_extension(&cached, &[1, 2, 3, 4, 5, 6]));
        assert!(!is_prefix_extension(&cached, &[1, 2, 9, 6]));
        assert!(!is_prefix_extension(&cached, &[1, 2, 3]));
        assert!(!is_prefix_extension(&cached, &[1, 2, 3, 4]));
        assert!(!is_prefix_extension(&[], &[1, 2]));
    }
}
