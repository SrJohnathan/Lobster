//! Cache da camada MTP (`nextn`) do Qwen4.
//!
//! O bloco MTP é uma camada QSA completa fora do tronco. O cache guarda o KV e
//! o indexador dessa camada em posições alinhadas às do tronco, mas com
//! comprimento próprio para que o rascunho possa avançar e recuar sem tocar no
//! cache do tronco.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::KvCacheDtype;
use crate::error::ModelError;

use super::config::Qwen4Config;
use super::qsa_cache::QsaCache;

/// Contador de identificadores de cache para os buffers persistentes do plano
/// Vulkan (faixa própria, acima da usada pelo tronco Qwen4).
static NEXT_MTP_CACHE_ID: AtomicU64 = AtomicU64::new(1 << 34);

/// Cache QSA exclusivo do bloco MTP.
pub struct Qwen4MtpCache {
    qsa: QsaCache,
    len: usize,
    capacity: usize,
    /// Identificador único do cache para os buffers persistentes do plano.
    device_id: u64,
    /// `true` quando o estado QSA só existe no dispositivo (o host está
    /// desatualizado); `false` quando o host manda.
    qsa_on_device: bool,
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
        Self::build(config, capacity, None)
    }

    /// Como [`new`](Self::new), com KV quantizado por tensor (K e V).
    ///
    /// O caminho híbrido do MTP usa `Q4_0`/`Q4_0`, o formato dos buffers
    /// residentes do plano Vulkan.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`new`](Self::new) e erro adicional se um
    /// formato quantizado não couber no `head_dim`.
    pub fn new_with_dtypes(
        config: &Qwen4Config,
        capacity: usize,
        keys_dtype: KvCacheDtype,
        values_dtype: KvCacheDtype,
    ) -> Result<Self, ModelError> {
        Self::build(config, capacity, Some((keys_dtype, values_dtype)))
    }

    // Construção comum; `dtypes` ativos trocam o construtor da camada QSA.
    fn build(
        config: &Qwen4Config,
        capacity: usize,
        dtypes: Option<(KvCacheDtype, KvCacheDtype)>,
    ) -> Result<Self, ModelError> {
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
        let qsa = match dtypes {
            None => QsaCache::new(
                config.n_kv_heads,
                config.head_dim,
                config.indexer_key_length,
                config.compress_ratio,
                capacity,
            )?,
            Some((keys_dtype, values_dtype)) => QsaCache::new_with_dtypes(
                config.n_kv_heads,
                config.head_dim,
                config.indexer_key_length,
                config.compress_ratio,
                capacity,
                keys_dtype,
                values_dtype,
            )?,
        };
        Ok(Self {
            qsa,
            len: 0,
            capacity,
            device_id: NEXT_MTP_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            qsa_on_device: false,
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
        // O host zerado é a verdade; o próximo passo no dispositivo reenvia.
        self.qsa_on_device = false;
    }

    /// Recua o comprimento do cache para `len` posições.
    ///
    /// As posições acima de `len` permanecem na memória, mas não são mais
    /// atendidas nem consideradas blocos completos do indexador; a próxima
    /// escrita nas mesmas posições as sobrescreve. O prefixo abaixo de `len`
    /// continua válido também nos buffers do dispositivo, quando existem —
    /// a próxima escrita no plano sobrescreve a posição corrente.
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

    /// Identificador único deste cache nos buffers persistentes do plano.
    pub(super) fn device_id(&self) -> u64 {
        self.device_id
    }

    /// Indica se o estado QSA só existe no dispositivo.
    pub(super) fn qsa_on_device(&self) -> bool {
        self.qsa_on_device
    }

    /// Marca o estado QSA como válido só no dispositivo.
    pub(super) fn mark_qsa_on_device(&mut self) {
        self.qsa_on_device = true;
    }

    /// Marca o host como cópia válida do estado QSA.
    pub(super) fn mark_qsa_host_valid(&mut self) {
        self.qsa_on_device = false;
    }

    /// Indica se o cache K/V usa o formato q4_0 esperado pelo plano Vulkan.
    pub(super) fn supports_device_q4_0(&self) -> bool {
        self.qsa.supports_device_q4_0()
    }
}
