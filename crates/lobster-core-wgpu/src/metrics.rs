//! Informações do dispositivo e métricas de execução do backend WGPU.

/// Identificação do adaptador WGPU escolhido.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgpuDeviceInfo {
    /// Nome comercial do adaptador.
    pub device_name: String,
    /// Backend gráfico usado (`vulkan`, `dx12`, etc.).
    pub backend: &'static str,
    /// Tipo do dispositivo (`discrete`, `integrated`, `virtual`, `cpu` ou `other`).
    pub device_type: &'static str,
    /// Identificador do fornecedor reportado pelo backend.
    pub vendor_id: u32,
    /// Identificador do dispositivo reportado pelo backend.
    pub device_id: u32,
    /// Nome do driver reportado pelo adaptador.
    pub driver: String,
    /// Informações adicionais do driver.
    pub driver_info: String,
    /// Maior tamanho de binding de storage buffer aceito, em bytes.
    pub max_storage_buffer_binding_size: u64,
}

/// Contadores acumulados de execução e memória do backend.
///
/// As métricas separam upload (parâmetros e operandos enviados com
/// `write_buffer`), despacho (gravação e submissão do comando de computação,
/// cópia para readback e espera do dispositivo) e download (mapeamento e
/// leitura das saídas), além de contabilizar buffers temporários e bytes
/// trafegados.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WgpuMetrics {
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
    /// Quantidade de buffers temporários criados (reutilizações do pool não
    /// contam).
    pub buffers_allocated: u64,
    /// Soma dos bytes dos buffers temporários criados, em bytes.
    pub buffer_bytes_allocated: u64,
    /// Maior quantidade simultânea de bytes em buffers vivos (inclui o pool).
    pub peak_live_buffer_bytes: u64,
    /// Tempo gasto em uploads (parâmetros e operandos).
    pub upload_ns: u64,
    /// Tempo gasto em gravação, submissão, cópia e espera (dispatch + sync).
    pub dispatch_ns: u64,
    /// Tempo gasto em downloads (mapeamento e leitura).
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
    /// Entrada e saída (no lugar); o conteúdo inicial é enviado ao buffer.
    ReadWrite(&'a [u8]),
    /// Saída nova, sem conteúdo inicial, com o tamanho lógico em bytes.
    Write(usize),
}
