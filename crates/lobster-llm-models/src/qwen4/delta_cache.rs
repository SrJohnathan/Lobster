//! Cache de uma camada de atenção linear (delta net): histórico da conv e
//! estado recorrente.
//!
//! O histórico da conv guarda as `conv_kernel - 1` entradas anteriores por
//! canal, em ordem cronológica (mais antiga primeiro). O estado recorrente é
//! guardado transposto por cabeça: `M[j * head_dim + i] = S[i][j]`, igual ao
//! kernel de referência do llama.cpp (`ggml_compute_forward_gated_delta_net`).

use crate::error::ModelError;

/// Histórico da conv causal e estado recorrente de uma camada linear.
pub(super) struct DeltaCache {
    history: Vec<f32>,
    state: Vec<f32>,
}

impl DeltaCache {
    /// Aloca o cache da camada com histórico e estado zerados.
    ///
    /// Erros: dimensão zero ou tamanho que excede `usize`.
    pub(super) fn new(
        conv_kernel: usize,
        channels: usize,
        n_v_heads: usize,
        head_dim: usize,
    ) -> Result<Self, ModelError> {
        if conv_kernel == 0 || channels == 0 || n_v_heads == 0 || head_dim == 0 {
            return Err(ModelError::InvalidConfig(
                "dimensões do cache delta net inválidas",
            ));
        }
        let history_len = (conv_kernel - 1)
            .checked_mul(channels)
            .ok_or(ModelError::InvalidConfig("histórico da conv excede usize"))?;
        let state_len = n_v_heads
            .checked_mul(head_dim)
            .and_then(|size| size.checked_mul(head_dim))
            .ok_or(ModelError::InvalidConfig("estado delta net excede usize"))?;
        Ok(Self {
            history: vec![0.0; history_len],
            state: vec![0.0; state_len],
        })
    }

    /// Zera histórico e estado ao descartar a sequência.
    pub(super) fn clear(&mut self) {
        self.history.fill(0.0);
        self.state.fill(0.0);
    }

    /// Histórico da conv e estado recorrente mutáveis para um passo.
    pub(super) fn parts_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        (&mut self.history, &mut self.state)
    }

    /// Histórico da conv somente leitura (envio ao dispositivo no plano).
    pub(super) fn history(&self) -> &[f32] {
        &self.history
    }

    /// Estado recorrente somente leitura (envio ao dispositivo no plano).
    pub(super) fn state(&self) -> &[f32] {
        &self.state
    }

    /// Cópia do histórico da conv e do estado recorrente.
    pub(super) fn snapshot(&self) -> (Vec<f32>, Vec<f32>) {
        (self.history.clone(), self.state.clone())
    }

    /// Copia histórico e estado para buffers já alocados.
    pub(super) fn write_snapshot(&self, history: &mut Vec<f32>, state: &mut Vec<f32>) {
        history.clear();
        history.extend_from_slice(&self.history);
        state.clear();
        state.extend_from_slice(&self.state);
    }

    /// Restaura histórico e estado de uma cópia anterior.
    pub(super) fn restore(&mut self, history: &[f32], state: &[f32]) -> Result<(), ModelError> {
        if history.len() != self.history.len() || state.len() != self.state.len() {
            return Err(ModelError::InvalidConfig(
                "cópia do cache delta net com dimensão inválida",
            ));
        }
        self.history.copy_from_slice(history);
        self.state.copy_from_slice(state);
        Ok(())
    }
}
