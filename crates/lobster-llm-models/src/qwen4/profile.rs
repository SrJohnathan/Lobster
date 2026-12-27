//! Perfil opcional do forward do Qwen4, seção por seção.
//!
//! Ativado por `LOBSTER_QWEN4_PROFILE=1`. Acumula o tempo de cada seção em
//! contadores atômicos e imprime o resumo do token ao fim de cada um, em
//! `stderr`. Estáticos não são destruídos na saída do processo, então o resumo
//! é impresso por token, não no fim da execução. O caminho desligado custa uma
//! leitura de `OnceLock` por marcação.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Seções medidas no forward do Qwen4.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Section {
    /// Embedding do token.
    Embed,
    /// Cabeamento das hyper-connections (`mix`).
    Mix,
    /// Bloco de atenção (QSA ou delta net).
    Attn,
    /// FFN MoE (roteador, especialistas e compartilhado).
    Moe,
    /// PLE por n-grama.
    Ple,
    /// Cabeça HC final.
    Head,
    /// Projeções Q/K/V/O da atenção (inclui normalizações e RoPE).
    AttnProj,
    /// Indexador da QSA: escrita das chaves e seleção de células.
    AttnIndex,
    /// Núcleo da atenção sobre as células selecionadas ou densas.
    AttnCore,
    /// Roteador do MoE: logits, softmax e seleção dos especialistas.
    MoeRouter,
    /// Projeções `gate` e `up` dos especialistas escolhidos, em um despacho.
    MoeGateUp,
    /// Projeções `down` e acúmulo ponderado por especialista.
    MoeDown,
    /// Especialista compartilhado (`gate`, `up`, `down` e escala).
    MoeShared,
}

/// Quantidade de seções medidas.
const SECTIONS: usize = 13;

/// Nomes das seções na ordem de [`Section`].
const NAMES: [&str; SECTIONS] = [
    "embed",
    "mix",
    "attn",
    "moe",
    "ple",
    "head",
    "qkv",
    "index",
    "acore",
    "moerouter",
    "moegateup",
    "moedown",
    "moeshared",
];

impl Section {
    /// Índice da seção nos contadores.
    const fn index(self) -> usize {
        match self {
            Section::Embed => 0,
            Section::Mix => 1,
            Section::Attn => 2,
            Section::Moe => 3,
            Section::Ple => 4,
            Section::Head => 5,
            Section::AttnProj => 6,
            Section::AttnIndex => 7,
            Section::AttnCore => 8,
            Section::MoeRouter => 9,
            Section::MoeGateUp => 10,
            Section::MoeDown => 11,
            Section::MoeShared => 12,
        }
    }
}

/// Nanossegundos acumulados por seção.
static NANOS: [AtomicU64; SECTIONS] = [const { AtomicU64::new(0) }; SECTIONS];
/// Tokens contados (para a média por token).
static TOKENS: AtomicU64 = AtomicU64::new(0);

/// Indica se o perfil está ligado pela variável de ambiente.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LOBSTER_QWEN4_PROFILE")
            .map(|value| value != "0" && !value.is_empty())
            .unwrap_or(false)
    })
}

/// Marcação de início de uma seção; soma o tempo na saída de escopo.
pub(crate) struct Timer {
    section: Section,
    start: Instant,
}

impl Timer {
    /// Inicia a marcação de `section` (ou uma marcação inerte se o perfil
    /// estiver desligado).
    pub(crate) fn start(section: Section) -> Option<Self> {
        enabled().then(|| Timer {
            section,
            start: Instant::now(),
        })
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let nanos = self.start.elapsed().as_nanos() as u64;
        add(self.section, nanos);
    }
}

/// Soma `nanos` na seção (usado pelo teste e pelo [`Timer`]).
fn add(section: Section, nanos: u64) {
    NANOS[section.index()].fetch_add(nanos, Ordering::Relaxed);
}

/// Imprime o resumo do token atual e zera os contadores.
///
/// Chamado ao fim de cada token do tronco; sem o perfil ligado, não faz nada.
pub(crate) fn finish_token() {
    if !enabled() {
        return;
    }
    let total: u64 = NANOS.iter().map(|cell| cell.load(Ordering::Relaxed)).sum();
    let token = TOKENS.fetch_add(1, Ordering::Relaxed);
    let parts: Vec<String> = NAMES
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let nanos = NANOS[index].swap(0, Ordering::Relaxed);
            format!("{name} {:.2}", nanos as f64 / 1e6)
        })
        .collect();
    eprintln!(
        "token {token}: total {:.1} ms | {}",
        total as f64 / 1e6,
        parts.join(" | ")
    );
}

/// Imprime o resumo médio por token de um lote e zera os contadores.
///
/// Chamado ao fim de cada chunk do prefill em lote; a média divide o tempo
/// acumulado pelas seções pelo número de tokens do chunk.
pub(crate) fn finish_batch(tokens: usize) {
    if !enabled() || tokens == 0 {
        return;
    }
    let total: u64 = NANOS.iter().map(|cell| cell.load(Ordering::Relaxed)).sum();
    let first = TOKENS.fetch_add(tokens as u64, Ordering::Relaxed);
    let divisor = tokens as f64;
    let parts: Vec<String> = NAMES
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let nanos = NANOS[index].swap(0, Ordering::Relaxed);
            format!("{name} {:.2}", nanos as f64 / 1e6 / divisor)
        })
        .collect();
    eprintln!(
        "lote {first}..{}: total {:.1} ms/token | {}",
        first + tokens as u64,
        total as f64 / 1e6 / divisor,
        parts.join(" | ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contadores_somam_por_secao() {
        let before = NANOS[Section::Moe.index()].load(Ordering::Relaxed);
        add(Section::Moe, 1_000);
        add(Section::Moe, 500);
        let after = NANOS[Section::Moe.index()].load(Ordering::Relaxed);
        assert_eq!(after - before, 1_500);
    }

    #[test]
    fn nomes_cobrem_todas_as_secoes() {
        assert_eq!(NAMES.len(), SECTIONS);
        for (name, section) in NAMES.iter().zip([
            Section::Embed,
            Section::Mix,
            Section::Attn,
            Section::Moe,
            Section::Ple,
            Section::Head,
            Section::AttnProj,
            Section::AttnIndex,
            Section::AttnCore,
            Section::MoeRouter,
            Section::MoeGateUp,
            Section::MoeDown,
            Section::MoeShared,
        ]) {
            assert_eq!(*name, NAMES[section.index()]);
        }
    }
}
