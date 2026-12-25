//! Perfil opcional do Gemma 4 por categoria de operação.
//!
//! Fica desligado por padrão; ativa com `LOBSTER_GEMMA4_PROFILE=1` ou
//! [`enable`]. As categorias medem o trabalho próprio do modelo fora do
//! backend (matemática escalar e decodificação PLE), complementando o
//! `TimingBackend` dos exemplos de perfil.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static LINEAR: AtomicU64 = AtomicU64::new(0);
static RMS: AtomicU64 = AtomicU64::new(0);
static ROPE: AtomicU64 = AtomicU64::new(0);
static ATTENTION: AtomicU64 = AtomicU64::new(0);
static GELU: AtomicU64 = AtomicU64::new(0);
static PLE_Q5: AtomicU64 = AtomicU64::new(0);

/// Liga o perfil para o processo atual.
pub fn enable() {
    ENABLED.store(true, Ordering::Relaxed);
}

/// Indica se o perfil está ativo (variável de ambiente ou [`enable`]).
pub(super) fn enabled() -> bool {
    if ENABLED.load(Ordering::Relaxed) {
        return true;
    }
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var_os("LOBSTER_GEMMA4_PROFILE").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

// Mede `f` no contador quando o perfil está ativo; sem perfil, só chama `f`.
fn time<T>(slot: &AtomicU64, f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return f();
    }
    let start = Instant::now();
    let output = f();
    let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    slot.fetch_add(nanos, Ordering::Relaxed);
    output
}

/// Mede um produto linear completo (preparo de tensores + backend).
pub(super) fn linear<T>(f: impl FnOnce() -> T) -> T {
    time(&LINEAR, f)
}

/// Mede RMSNorm escalar do Gemma 4.
pub(super) fn rms<T>(f: impl FnOnce() -> T) -> T {
    time(&RMS, f)
}

/// Mede RoPE escalar do Gemma 4.
pub(super) fn rope<T>(f: impl FnOnce() -> T) -> T {
    time(&ROPE, f)
}

/// Mede a atenção causal escalar do Gemma 4.
pub(super) fn attention<T>(f: impl FnOnce() -> T) -> T {
    time(&ATTENTION, f)
}

/// Mede a aplicação de GELU sobre gate/up e sobre o PLE.
pub(super) fn gelu<T>(f: impl FnOnce() -> T) -> T {
    time(&GELU, f)
}

/// Mede a decodificação da linha Q5_K da tabela PLE.
pub(super) fn ple_q5<T>(f: impl FnOnce() -> T) -> T {
    time(&PLE_Q5, f)
}

/// Lê e zera os contadores do perfil (nanossegundos por categoria).
pub fn take() -> Vec<(&'static str, u64)> {
    [
        ("linear", &LINEAR),
        ("rms", &RMS),
        ("rope", &ROPE),
        ("attention", &ATTENTION),
        ("gelu", &GELU),
        ("ple_q5", &PLE_Q5),
    ]
    .into_iter()
    .map(|(name, counter)| (name, counter.swap(0, Ordering::Relaxed)))
    .collect()
}
