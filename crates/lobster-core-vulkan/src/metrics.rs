//! Informações do dispositivo e métricas de execução do backend Vulkan.

/// Identificação do adaptador Vulkan escolhido.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanDeviceInfo {
    /// Nome comercial do dispositivo.
    pub device_name: String,
    /// Versão da API Vulkan suportada pelo dispositivo.
    pub api_version: u32,
    /// Versão do driver reportada.
    pub driver_version: u32,
    /// Identificador do fornecedor (PCI vendor ID).
    pub vendor_id: u32,
    /// Identificador do dispositivo.
    pub device_id: u32,
    /// Tipo do dispositivo (`discrete`, `integrated`, `virtual`, `cpu` ou `other`).
    pub device_type: &'static str,
    /// Maior intervalo de storage buffer aceito, em bytes.
    pub max_storage_buffer_range: u64,
}

/// Contadores acumulados de execução e memória do backend.
///
/// As métricas separam upload (cópia host → buffer), despacho (gravação do
/// comando, submissão e espera do fence) e download (cópia buffer → host),
/// além de contabilizar alocações temporárias e bytes trafegados.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VulkanMetrics {
    /// Bytes dos operandos enviados do host para a GPU (pesos em cache miss
    /// contam; acertos no cache não são transferidos).
    pub upload_bytes: u64,
    /// Bytes lidos da GPU para o host.
    pub download_bytes: u64,
    /// Acertos de pesos no cache persistente.
    pub weight_cache_hits: u64,
    /// Misses de pesos no cache persistente (peso enviado ao dispositivo).
    pub weight_cache_misses: u64,
    /// Entradas de pesos removidas por exceder o orçamento do cache.
    pub weight_cache_evictions: u64,
    /// Bytes atualmente ocupados pelo cache persistente de pesos.
    pub weight_cache_bytes: u64,
    /// Quantidade de despachos de computação submetidos.
    pub dispatches: u64,
    /// Quantidade de sincronizações host-dispositivo (submissões seguidas de
    /// espera do fence): uma por `commit` do plano e uma por operação
    /// síncrona que precisou submeter.
    pub syncs: u64,
    /// Quantidade de buffers temporários alocados no dispositivo (reutilizações
    /// do pool não contam).
    pub buffers_allocated: u64,
    /// Soma dos bytes dos buffers temporários alocados, em bytes.
    pub buffer_bytes_allocated: u64,
    /// Maior quantidade simultânea de bytes em buffers vivos (inclui o pool).
    pub peak_live_buffer_bytes: u64,
    /// Bytes de memória de dispositivo efetivamente alocados e vivos
    /// (lajes criadas + alocações dedicadas, sem staging host-visível).
    pub device_memory_bytes: u64,
    /// Maior quantidade de bytes alocados no dispositivo desde o último reset.
    pub peak_device_memory_bytes: u64,
    /// Tempo gasto em uploads (mapeamento e cópia).
    pub upload_ns: u64,
    /// Tempo gasto em gravação, submissão e espera do fence (dispatch + sync).
    pub dispatch_ns: u64,
    /// Tempo gasto em downloads (mapeamento e cópia).
    pub download_ns: u64,
    /// Tempo total das operações executadas.
    pub total_ns: u64,
}

/// Papel de um buffer em uma chamada de computação.
///
/// O índice do slot corresponde à ordem dos buffers no shader: o slot 0 ocupa
/// o binding 1, o slot 1 o binding 2, e assim por diante. O binding 0 é sempre
/// reservado ao buffer de parâmetros.
pub(crate) enum Slot<'a> {
    /// Binding não usado; aponta para um buffer fictício de 4 bytes.
    Empty,
    /// Entrada somente leitura, sempre enviada do host.
    Read(&'a [u8]),
    /// Peso somente leitura; pode ser reutilizado pelo cache de pesos.
    Weight(&'a lobster_core_tensor::Tensor),
    /// Peso Q8_0 resolvido no layout de planos de `mat_mul_q8_0`.
    WeightQ8Planes(&'a lobster_core_tensor::Tensor),
    /// Entrada e saída (no lugar); o conteúdo inicial é enviado ao buffer.
    ReadWrite(&'a [u8]),
    /// Saída nova, sem conteúdo inicial, com o tamanho lógico em bytes.
    Write(usize),
}
