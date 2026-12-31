//! Cache híbrido do Qwen4: KV/indexador nas camadas QSA e estado recorrente
//! nas camadas lineares.
//!
//! Camadas de atenção completa (`!recurrent`) guardam K/V em F32
//! `[n_kv, capacity, head_dim]` e as chaves cruas/agrupadas do indexador QSA;
//! camadas lineares guardam o histórico da conv e o estado delta net.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::ModelError;

use super::config::Qwen4Config;
use super::delta_cache::DeltaCache;
use super::ple_cache::PleCache;
use super::qsa_cache::QsaCache;

/// Contador de identificadores de cache para os buffers persistentes do plano
/// Vulkan (faixa própria, acima da usada pelo cache K/V do Gemma 4).
static NEXT_QWEN4_CACHE_ID: AtomicU64 = AtomicU64::new(1 << 33);

/// Cópia do estado recorrente do cache Qwen4 (delta net e PLE).
///
/// Usada para recuar o cache após tokens especulativos rejeitados: o KV das
/// camadas QSA é sobrescrito nas próximas posições, mas o estado recorrente e o
/// histórico das convs precisam voltar exatamente ao ponto aceito.
#[derive(Clone, Debug)]
pub struct Qwen4RecurrentSnapshot {
    deltas: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    ple: Option<(Vec<f32>, Vec<Option<u32>>)>,
}

/// Cache de uma sequência Qwen4.
///
/// `len` é a quantidade de tokens já processados; cada camada QSA escreve na
/// posição `len` e o chamador avança o cache uma vez após o token inteiro.
pub struct Qwen4Cache {
    len: usize,
    capacity: usize,
    n_kv_heads: usize,
    head_dim: usize,
    indexer_dim: usize,
    kpool: usize,
    layers: Vec<Option<QsaCache>>,
    /// Dimensões esperadas das camadas lineares `(kernel, canais, n_v, head_dim)`.
    ssm: (usize, usize, usize, usize),
    deltas: Vec<Option<DeltaCache>>,
    /// Dimensões esperadas do PLE `(kernel, dilação, canais)`, quando existe.
    ple: (usize, usize, usize),
    /// Camada que aplica o PLE, quando o modelo a declara.
    ple_layer: Option<usize>,
    /// Histórico da camada PLE (só existe quando o modelo declara a camada).
    ple_cache: Option<PleCache>,
    /// Identificador único do cache para os buffers persistentes do plano.
    device_id: u64,
    /// Por camada: `true` quando o estado delta net do dispositivo é a cópia
    /// válida (o host está desatualizado); `false` quando o host manda.
    delta_device: Vec<bool>,
    /// Por camada: `true` quando o estado QSA (KV q4_0 e indexador) do
    /// dispositivo é a cópia válida; `false` quando o host manda.
    qsa_device: Vec<bool>,
}

impl std::fmt::Debug for Qwen4Cache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Cache")
            .field("len", &self.len)
            .field("capacity", &self.capacity)
            .field(
                "qsa_layers",
                &self.layers.iter().filter(|l| l.is_some()).count(),
            )
            .field(
                "delta_layers",
                &self.deltas.iter().filter(|l| l.is_some()).count(),
            )
            .finish()
    }
}

impl Qwen4Cache {
    /// Aloca o cache com a capacidade informada (posições).
    ///
    /// Camadas não recorrentes do tronco recebem cache QSA (K/V e indexador);
    /// as lineares recebem histórico da conv e estado delta net zerados.
    /// Erros: capacidade zero, dimensões inválidas ou alocação falha.
    pub fn new(config: &Qwen4Config, capacity: usize) -> Result<Self, ModelError> {
        Self::build(config, capacity, None)
    }

    /// Como [`new`](Self::new), com KV quantizado por tensor (K e V).
    ///
    /// # Errors
    ///
    /// Retorna erro adicional se um formato quantizado não couber no
    /// `head_dim`.
    pub fn new_with_dtypes(
        config: &Qwen4Config,
        capacity: usize,
        keys_dtype: crate::KvCacheDtype,
        values_dtype: crate::KvCacheDtype,
    ) -> Result<Self, ModelError> {
        Self::build(config, capacity, Some((keys_dtype, values_dtype)))
    }

    // Construção comum; `dtypes` ativos trocam o construtor das camadas QSA.
    fn build(
        config: &Qwen4Config,
        capacity: usize,
        dtypes: Option<(crate::KvCacheDtype, crate::KvCacheDtype)>,
    ) -> Result<Self, ModelError> {
        if capacity == 0 {
            return Err(ModelError::InvalidConfig(
                "capacidade do cache deve ser maior que zero",
            ));
        }
        if config.n_kv_heads == 0
            || config.head_dim == 0
            || config.indexer_key_length == 0
            || config.compress_ratio <= 1
        {
            return Err(ModelError::InvalidConfig("dimensões do cache inválidas"));
        }
        let ssm = &config.ssm;
        let key_dim =
            ssm.state_size
                .checked_mul(ssm.group_count)
                .ok_or(ModelError::InvalidConfig(
                    "dimensão do cache delta net excede usize",
                ))?;
        let value_dim =
            ssm.state_size
                .checked_mul(ssm.time_step_rank)
                .ok_or(ModelError::InvalidConfig(
                    "dimensão do cache delta net excede usize",
                ))?;
        let channels = key_dim
            .checked_mul(2)
            .and_then(|size| size.checked_add(value_dim))
            .ok_or(ModelError::InvalidConfig(
                "dimensão do cache delta net excede usize",
            ))?;
        let hc_dim =
            config
                .hc_count
                .checked_mul(config.n_embd)
                .ok_or(ModelError::InvalidConfig(
                    "dimensão do cache PLE excede usize",
                ))?;
        let (ple, ple_cache) = match &config.ple {
            Some(ple) => (
                (ple.conv_kernel, ple.ngram_size, hc_dim),
                Some(PleCache::new(ple.conv_kernel, ple.ngram_size, hc_dim)?),
            ),
            None => ((0, 0, 0), None),
        };
        let mut layers = Vec::with_capacity(config.n_layers);
        let mut deltas = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            if config.is_recurrent(layer) {
                layers.push(None);
                deltas.push(Some(DeltaCache::new(
                    ssm.conv_kernel,
                    channels,
                    ssm.time_step_rank,
                    ssm.state_size,
                )?));
            } else {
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
                layers.push(Some(qsa));
                deltas.push(None);
            }
        }
        Ok(Self {
            len: 0,
            capacity,
            n_kv_heads: config.n_kv_heads,
            head_dim: config.head_dim,
            indexer_dim: config.indexer_key_length,
            kpool: config.compress_ratio,
            layers,
            ssm: (
                ssm.conv_kernel,
                channels,
                ssm.time_step_rank,
                ssm.state_size,
            ),
            deltas,
            ple,
            ple_layer: config.ple.as_ref().map(|ple| ple.layer),
            ple_cache,
            device_id: NEXT_QWEN4_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            delta_device: vec![false; config.n_layers],
            qsa_device: vec![false; config.n_layers],
        })
    }

    /// Quantidade de tokens já processados.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Indica se o cache está vazio.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Capacidade máxima de posições.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Salva uma cópia do estado recorrente (delta net e PLE).
    #[must_use]
    pub fn snapshot_recurrent(&self) -> Qwen4RecurrentSnapshot {
        Qwen4RecurrentSnapshot {
            deltas: self
                .deltas
                .iter()
                .map(|delta| delta.as_ref().map(DeltaCache::snapshot))
                .collect(),
            ple: self.ple_cache.as_ref().map(PleCache::snapshot),
        }
    }

    /// Atualiza `snapshot` com o estado recorrente atual, reutilizando buffers.
    ///
    /// # Errors
    ///
    /// Retorna erro se `snapshot` não tiver a mesma disposição de camadas do
    /// cache (use [`Self::snapshot_recurrent`] para criar a primeira cópia).
    pub fn save_recurrent_into(
        &self,
        snapshot: &mut Qwen4RecurrentSnapshot,
    ) -> Result<(), ModelError> {
        if snapshot.deltas.len() != self.deltas.len()
            || snapshot.ple.is_some() != self.ple_cache.is_some()
        {
            return Err(ModelError::InvalidConfig(
                "cópia do estado recorrente incompatível com o cache",
            ));
        }
        for (target, saved) in self.deltas.iter().zip(snapshot.deltas.iter_mut()) {
            match (target, saved) {
                (Some(delta), Some((history, state))) => delta.write_snapshot(history, state),
                (None, None) => {}
                _ => {
                    return Err(ModelError::InvalidConfig(
                        "cópia do estado recorrente incompatível com as camadas",
                    ));
                }
            }
        }
        match (&self.ple_cache, snapshot.ple.as_mut()) {
            (Some(ple), Some((history, prev))) => ple.write_snapshot(history, prev),
            (None, None) => {}
            _ => {
                return Err(ModelError::InvalidConfig(
                    "cópia do estado PLE incompatível com o cache",
                ));
            }
        }
        Ok(())
    }

    /// Restaura o estado recorrente de uma cópia e ajusta `len` para `len`.
    ///
    /// As posições QSA acima de `len` ficam com dados antigos, mas não são
    /// atendidas nem formam blocos completos do indexador; próximas escritas
    /// nas mesmas posições as sobrescrevem.
    ///
    /// # Errors
    ///
    /// Retorna erro se a cópia não corresponder às camadas do cache ou se
    /// `len` exceder a capacidade.
    pub fn restore_recurrent(
        &mut self,
        snapshot: &Qwen4RecurrentSnapshot,
        len: usize,
    ) -> Result<(), ModelError> {
        if len > self.capacity {
            return Err(ModelError::ContextLengthExceeded {
                capacity: self.capacity,
            });
        }
        if snapshot.deltas.len() != self.deltas.len()
            || snapshot.ple.is_some() != self.ple_cache.is_some()
        {
            return Err(ModelError::InvalidConfig(
                "cópia do estado recorrente incompatível com o cache",
            ));
        }
        for (target, saved) in self.deltas.iter_mut().zip(&snapshot.deltas) {
            match (target, saved) {
                (Some(delta), Some((history, state))) => delta.restore(history, state)?,
                (None, None) => {}
                _ => {
                    return Err(ModelError::InvalidConfig(
                        "cópia do estado recorrente incompatível com as camadas",
                    ));
                }
            }
        }
        match (&mut self.ple_cache, &snapshot.ple) {
            (Some(ple), Some((history, prev))) => ple.restore(history, prev)?,
            (None, None) => {}
            _ => {
                return Err(ModelError::InvalidConfig(
                    "cópia do estado PLE incompatível com o cache",
                ));
            }
        }
        self.len = len;
        self.delta_device.fill(false);
        self.qsa_device.fill(false);
        Ok(())
    }

    /// Descarta a sequência atual: zera `len`, o estado recorrente e o
    /// histórico das camadas lineares; posições KV acima de `len` são
    /// ignoradas porque a próxima sequência as sobrescreve.
    pub fn reset(&mut self) {
        self.len = 0;
        for delta in self.deltas.iter_mut().flatten() {
            delta.clear();
        }
        if let Some(ple) = self.ple_cache.as_mut() {
            ple.clear();
        }
        // O host zerado é a verdade; o próximo passo no dispositivo reenvia.
        self.delta_device.fill(false);
        self.qsa_device.fill(false);
    }

    /// Avança uma posição após processar um token inteiro.
    ///
    /// # Errors
    ///
    /// Retorna [`ModelError::ContextLengthExceeded`] se a capacidade acabou.
    pub fn advance(&mut self) -> Result<(), ModelError> {
        self.advance_by(1)
    }

    /// Avança `tokens` posições após processar um lote de tokens inteiro.
    ///
    /// # Errors
    ///
    /// Retorna [`ModelError::ContextLengthExceeded`] se a capacidade for
    /// insuficiente; nesse caso `len` não muda.
    pub fn advance_by(&mut self, tokens: usize) -> Result<(), ModelError> {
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

    // Posição de escrita do próximo token.
    pub(super) fn position(&self) -> usize {
        self.len
    }

    // Cache da camada QSA informada.
    pub(super) fn qsa_mut(&mut self, layer: usize) -> Result<&mut QsaCache, ModelError> {
        self.layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or(ModelError::InvalidConfig("camada sem cache QSA"))
    }

    // Dimensões globais para conferir contra a camada QSA.
    pub(super) fn dimensions(&self) -> (usize, usize, usize, usize) {
        (self.n_kv_heads, self.head_dim, self.indexer_dim, self.kpool)
    }

    // Dimensões esperadas para as camadas lineares.
    pub(super) fn delta_dimensions(&self) -> (usize, usize, usize, usize) {
        self.ssm
    }

    // Dimensões esperadas para a camada PLE.
    pub(super) fn ple_dimensions(&self) -> (usize, usize, usize) {
        self.ple
    }

    // Cache do histórico PLE; só existe para a camada declarada.
    pub(super) fn ple_mut(&mut self, layer: usize) -> Result<&mut PleCache, ModelError> {
        if self.ple_layer != Some(layer) {
            return Err(ModelError::InvalidConfig("camada sem cache PLE"));
        }
        self.ple_cache
            .as_mut()
            .ok_or(ModelError::InvalidConfig("camada sem cache PLE"))
    }

    // Cache da camada linear informada.
    pub(super) fn delta_mut(&mut self, layer: usize) -> Result<&mut DeltaCache, ModelError> {
        self.deltas
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or(ModelError::InvalidConfig("camada sem cache delta net"))
    }

    /// Identificador único deste cache nos buffers persistentes do plano.
    pub(super) fn device_id(&self) -> u64 {
        self.device_id
    }

    /// Indica se as cópias no host dos estados delta net estão atualizadas.
    pub(super) fn delta_host_valid(&self) -> bool {
        !self.delta_device.iter().any(|&on_device| on_device)
    }

    /// Indica se o estado delta net desta camada só existe no dispositivo.
    pub(super) fn delta_layer_on_device(&self, layer: usize) -> bool {
        self.delta_device.get(layer).copied().unwrap_or(false)
    }

    /// Marca o estado delta net desta camada como válido só no dispositivo.
    pub(super) fn mark_delta_layer_on_device(&mut self, layer: usize) {
        if let Some(slot) = self.delta_device.get_mut(layer) {
            *slot = true;
        }
    }

    /// Marca o host como cópia válida de todas as camadas delta net.
    pub(super) fn mark_delta_host_valid(&mut self) {
        self.delta_device.fill(false);
    }

    /// Indica se as cópias no host dos estados QSA estão atualizadas.
    pub(super) fn qsa_host_valid(&self) -> bool {
        !self.qsa_device.iter().any(|&on_device| on_device)
    }

    /// Indica se o estado QSA desta camada só existe no dispositivo.
    pub(super) fn qsa_layer_on_device(&self, layer: usize) -> bool {
        self.qsa_device.get(layer).copied().unwrap_or(false)
    }

    /// Marca o estado QSA desta camada como válido só no dispositivo.
    pub(super) fn mark_qsa_layer_on_device(&mut self, layer: usize) {
        if let Some(slot) = self.qsa_device.get_mut(layer) {
            *slot = true;
        }
    }

    /// Marca o host como cópia válida de todas as camadas QSA.
    pub(super) fn mark_qsa_host_valid(&mut self) {
        self.qsa_device.fill(false);
    }

    /// Indica se o host é a cópia válida de todo o estado recorrente (delta
    /// net e QSA) — falso quando alguma camada só existe no dispositivo.
    pub(super) fn device_state_host_valid(&self) -> bool {
        self.delta_host_valid() && self.qsa_host_valid()
    }
}
