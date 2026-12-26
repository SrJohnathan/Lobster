//! Orçamento único de memória para as cópias repackadas (Q4_K, Q6_K e Q8_0).
//!
//! O repack troca a leitura direta dos pesos no mmap por uma cópia privada
//! (Q6_K usa o layout expandido, ~30% maior). Q4_K, Q6_K e Q8_0 compartilham
//! o mesmo limite, que por padrão é metade da memória física disponível;
//! `LOBSTER_REPACK_MAX_MB` (ou o alias legado `LOBSTER_Q8_0_REPACK_MAX_MB`)
//! sobrescreve o valor em MiB e `0` desliga os repacks. `LOBSTER_REPACK=0`
//! também desliga todos.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Resultado da decisão de repack registrada na carga do modelo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepackStatus {
    /// `preload_linear_weights` ainda não foi chamado.
    Pending,
    /// Todos os pesos elegíveis foram repackados.
    Enabled,
    /// Repack desligado por configuração (limite zero ou `LOBSTER_REPACK=0`).
    Disabled,
    /// O total elegível excede o limite; nada foi repackado.
    OverBudget,
    /// Não há pesos elegíveis (formato/forma não suportados ou sem AVX2/F16C).
    NothingEligible,
}

impl RepackStatus {
    /// Estado legível para o registro de carga (`ligado` ou `desligado`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Enabled => "ligado",
            Self::Pending | Self::Disabled | Self::OverBudget | Self::NothingEligible => {
                "desligado"
            }
        }
    }

    /// Motivo legível da decisão.
    #[must_use]
    pub fn reason(self) -> &'static str {
        match self {
            Self::Pending => "carregamento_nao_reportado",
            Self::Enabled => "todos_os_pesos_elegiveis",
            Self::Disabled => "desligado_por_configuracao",
            Self::OverBudget => "orcamento_insuficiente",
            Self::NothingEligible => "sem_pesos_elegiveis",
        }
    }
}

/// Registro da decisão de repack tomada na carga.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RepackReport {
    pub(crate) status: RepackStatus,
    pub(crate) eligible_bytes: usize,
    pub(crate) used_bytes: usize,
}

/// Limite e uso corrente do orçamento, compartilhado pelos caches de repack.
pub(crate) struct RepackBudget {
    limit: usize,
    used: AtomicUsize,
    denied: AtomicBool,
    report: Mutex<Option<RepackReport>>,
}

impl RepackBudget {
    /// Cria o orçamento a partir do ambiente e da memória disponível.
    pub(crate) fn from_env() -> Self {
        let disabled =
            std::env::var_os("LOBSTER_REPACK").as_deref() == Some(std::ffi::OsStr::new("0"));
        let override_mib = if disabled {
            Some(0)
        } else {
            env_mib("LOBSTER_REPACK_MAX_MB").or_else(|| env_mib("LOBSTER_Q8_0_REPACK_MAX_MB"))
        };
        Self::with_limit(limit_from(override_mib, crate::memory::available_bytes()))
    }

    /// Cria um orçamento com limite explícito (usado nos testes).
    pub(crate) fn with_limit(limit: usize) -> Self {
        Self {
            limit,
            used: AtomicUsize::new(0),
            denied: AtomicBool::new(false),
            report: Mutex::new(None),
        }
    }

    /// Limite total em bytes.
    pub(crate) fn limit(&self) -> usize {
        self.limit
    }

    /// Bytes já reservados para cópias repackadas.
    pub(crate) fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    /// Bytes ainda disponíveis no orçamento.
    pub(crate) fn available(&self) -> usize {
        self.limit.saturating_sub(self.used())
    }

    /// Reserva `bytes` se o total não exceder o limite e o repack não estiver
    /// bloqueado.
    pub(crate) fn try_reserve(&self, bytes: usize) -> bool {
        if self.denied.load(Ordering::Relaxed) {
            return false;
        }
        let mut used = self.used.load(Ordering::Relaxed);
        loop {
            let Some(next) = used.checked_add(bytes) else {
                return false;
            };
            if next > self.limit {
                return false;
            }
            match self
                .used
                .compare_exchange_weak(used, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return true,
                Err(actual) => used = actual,
            }
        }
    }

    /// Devolve uma reserva que não resultou em cópia.
    pub(crate) fn release(&self, bytes: usize) {
        self.used.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Bloqueia qualquer repack posterior (decisão tudo-ou-nada da carga).
    pub(crate) fn deny(&self) {
        self.denied.store(true, Ordering::Relaxed);
    }

    /// Indica se o repack foi bloqueado.
    pub(crate) fn is_denied(&self) -> bool {
        self.denied.load(Ordering::Relaxed)
    }

    /// Guarda o resultado da decisão de carga.
    pub(crate) fn set_report(&self, report: RepackReport) {
        *self
            .report
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(report);
    }

    /// Último resultado registrado na carga, se houver.
    pub(crate) fn report(&self) -> Option<RepackReport> {
        *self
            .report
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Lê um limite em MiB de uma variável de ambiente (valor inválido é ignorado).
fn env_mib(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.trim().parse::<u64>().ok()
}

/// Limite efetivo em bytes a partir do override em MiB e da memória disponível.
fn limit_from(override_mib: Option<u64>, available: Option<u64>) -> usize {
    if let Some(mib) = override_mib {
        return usize::try_from(mib.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX);
    }
    let fallback = 8u64 * 1024 * 1024 * 1024;
    usize::try_from(available.unwrap_or(fallback) / 2).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limite_usa_ambiente_ou_metade_da_memoria() {
        assert_eq!(limit_from(Some(0), Some(16 << 30)), 0);
        assert_eq!(limit_from(Some(100), Some(16 << 30)), 100 * 1024 * 1024);
        assert_eq!(limit_from(None, Some(16 << 30)), 8 << 30);
        assert_eq!(limit_from(None, None), 4 << 30);
    }

    #[test]
    fn reserva_release_e_bloqueio() {
        let budget = RepackBudget::with_limit(100);
        assert_eq!(budget.used(), 0);
        assert!(budget.try_reserve(60));
        assert_eq!(budget.used(), 60);
        assert_eq!(budget.available(), 40);
        assert!(!budget.try_reserve(50));
        budget.release(60);
        assert_eq!(budget.used(), 0);
        assert!(budget.try_reserve(100));
        budget.deny();
        assert!(budget.is_denied());
        assert!(!budget.try_reserve(0));
        budget.release(100);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn registra_relatorio() {
        let budget = RepackBudget::with_limit(10);
        assert_eq!(budget.report(), None);
        let report = RepackReport {
            status: RepackStatus::OverBudget,
            eligible_bytes: 20,
            used_bytes: 0,
        };
        budget.set_report(report);
        assert_eq!(budget.report(), Some(report));
        assert_eq!(RepackStatus::Enabled.as_str(), "ligado");
        assert_eq!(RepackStatus::OverBudget.as_str(), "desligado");
        assert_eq!(RepackStatus::OverBudget.reason(), "orcamento_insuficiente");
    }
}
