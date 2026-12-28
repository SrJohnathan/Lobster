//! Cache da camada MTP (`nextn`) do Qwen4.
//!
//! O bloco MTP é uma camada QSA completa fora do tronco. O cache guarda o KV e
//! o indexador dessa camada em posições alinhadas às do tronco, mas com
//! comprimento próprio para que o rascunho possa avançar e recuar sem tocar no
//! cache do tronco.

use crate::error::ModelError;

use super::config::Qwen4Config;
use super::qsa_cache::QsaCache;

/// Cache QSA exclusivo do bloco MTP.
pub struct Qwen4MtpCache {
    qsa: QsaCache,
    len: usize,
    capacity: usize,
}

impl std::fmt::Debug for Qwen4MtpCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4MtpCache")
            .field("len", &self.len)
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

impl Qwen4MtpCache {
    /// Aloca o cache MTP com capacidade `capacity` posições.
    ///
    /// Exige que o modelo declare um bloco MTP e que a camada MTP seja de
    /// atenção completa (QSA).
    ///
    /// # Errors
    ///
    /// Retorna erro para capacidade zero, ausência de MTP no modelo, camada MTP
    /// linear ou falha de alocação.
    pub fn new(config: &Qwen4Config, capacity: usize) -> Result<Self, ModelError> {
        if capacity == 0 {
            return Err(ModelError::InvalidConfig(
                "capacidade do cache MTP deve ser maior que zero",
            ));
        }
        if config.nextn_predict_layers == 0 {
            return Err(ModelError::InvalidConfig(
                "modelo não declara bloco MTP para o cache",
            ));
        }
        if config.is_recurrent(config.n_layers) {
            return Err(ModelError::InvalidConfig(
                "camada MTP precisa ser de atenção completa",
            ));
        }
        let qsa = QsaCache::new(
            config.n_kv_heads,
            config.head_dim,
            config.indexer_key_length,
            config.compress_ratio,
            capacity,
        )?;
        Ok(Self {
            qsa,
            len: 0,
            capacity,
        })
    }

    /// Quantidade de posições já processadas no rascunho.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Indica se o cache MTP ainda está vazio.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Capacidade máxima de posições.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Descarta a sequência atual.
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Recua o comprimento do cache para `len` posições.
    ///
    /// As posições acima de `len` permanecem na memória, mas não são mais
    /// atendidas nem consideradas blocos completos do indexador; a próxima
    /// escrita nas mesmas posições as sobrescreve.
    ///
    /// # Errors
    ///
    /// Retorna erro se `len` exceder a capacidade.
    pub fn truncate(&mut self, len: usize) -> Result<(), ModelError> {
        if len > self.capacity {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        }
        self.len = len;
        Ok(())
    }

    // Posição de escrita do próximo token.
    pub(super) fn position(&self) -> usize {
        self.len
    }

    // Avança o comprimento depois de processar `tokens` posições.
    pub(super) fn advance_by(&mut self, tokens: usize) -> Result<(), ModelError> {
        let end = self
            .len
            .checked_add(tokens)
            .ok_or(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            })?;
        if end > self.capacity {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        }
        self.len = end;
        Ok(())
    }

    // Cache QSA da camada MTP.
    pub(super) fn qsa_mut(&mut self) -> &mut QsaCache {
        &mut self.qsa
    }
}
