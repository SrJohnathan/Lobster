//! Cache da camada PLE: histórico da conv dilatada e tokens anteriores.
//!
//! O histórico da conv guarda as últimas `(conv_kernel - 1) * ngram_size`
//! entradas por canal, em ordem cronológica (mais antiga primeiro), uma linha
//! de `hc * n_embd` valores por token. Os tokens anteriores alimentam o hash
//! do n-grama; `None` marca posições antes do início da sequência.

use crate::error::ModelError;

/// Histórico do PLE de uma sequência.
pub(super) struct PleCache {
    history: Vec<f32>,
    prev: Vec<Option<u32>>,
}

impl PleCache {
    /// Aloca o cache com histórico zerado e sem tokens anteriores.
    ///
    /// Erros: dimensão zero ou tamanho que excede `usize`.
    pub(super) fn new(
        conv_kernel: usize,
        dilation: usize,
        channels: usize,
    ) -> Result<Self, ModelError> {
        if conv_kernel == 0 || dilation == 0 || channels == 0 {
            return Err(ModelError::InvalidConfig(
                "dimensões do cache PLE inválidas",
            ));
        }
        let rows = (conv_kernel - 1)
            .checked_mul(dilation)
            .ok_or(ModelError::InvalidConfig("histórico do PLE excede usize"))?;
        let history_len = rows
            .checked_mul(channels)
            .ok_or(ModelError::InvalidConfig("histórico do PLE excede usize"))?;
        let keep = dilation
            .checked_sub(1)
            .ok_or(ModelError::InvalidConfig("janela do hash PLE inválida"))?;
        Ok(Self {
            history: vec![0.0; history_len],
            prev: vec![None; keep],
        })
    }

    /// Zera histórico e janela de tokens ao descartar a sequência.
    pub(super) fn clear(&mut self) {
        self.history.fill(0.0);
        self.prev.fill(None);
    }

    /// Histórico da conv e janela de tokens para um passo.
    pub(super) fn parts_mut(&mut self) -> (&mut [f32], &mut Vec<Option<u32>>) {
        (&mut self.history, &mut self.prev)
    }

    /// Cópia do histórico da conv e da janela de tokens.
    pub(super) fn snapshot(&self) -> (Vec<f32>, Vec<Option<u32>>) {
        (self.history.clone(), self.prev.clone())
    }

    /// Copia histórico e janela para buffers já alocados.
    pub(super) fn write_snapshot(&self, history: &mut Vec<f32>, prev: &mut Vec<Option<u32>>) {
        history.clear();
        history.extend_from_slice(&self.history);
        prev.clear();
        prev.extend_from_slice(&self.prev);
    }

    /// Restaura histórico e janela de uma cópia anterior.
    pub(super) fn restore(
        &mut self,
        history: &[f32],
        prev: &[Option<u32>],
    ) -> Result<(), ModelError> {
        if history.len() != self.history.len() || prev.len() != self.prev.len() {
            return Err(ModelError::InvalidConfig(
                "cópia do cache PLE com dimensão inválida",
            ));
        }
        self.history.copy_from_slice(history);
        self.prev.copy_from_slice(prev);
        Ok(())
    }
}
