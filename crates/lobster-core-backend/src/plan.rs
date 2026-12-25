//! Plano de execução residente no dispositivo.
//!
//! Um plano permite que o modelo encadeie operações usando tensores que
//! permanecem na GPU entre operações, gravando todos os despachos em um único
//! comando e fazendo apenas uma sincronização no final. O contrato é neutro:
//! o modelo não conhece o backend concreto e backends sem suporte retornam
//! `None` em [`Backend::begin_device_plan`](crate::Backend::begin_device_plan).

use lobster_core_tensor::{DType, Shape, Tensor};

use crate::{BackendError, RopeParams};

/// Identificador opaco de um tensor residente no dispositivo de um plano.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceTensorId(u32);

impl DeviceTensorId {
    /// Cria um identificador a partir do índice interno do backend.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Retorna o índice interno usado pelo backend.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Plano de operações executadas sobre tensores residentes no dispositivo.
///
/// As operações são apenas registradas; a execução acontece em
/// [`commit`](Self::commit), que deve ser chamado uma única vez antes de
/// [`read_output`](Self::read_output). Tensores alocados pelo plano continuam
/// válidos até a destruição do plano.
pub trait DevicePlan {
    /// Aloca um tensor residente com forma e tipo informados.
    ///
    /// Backends deste estágio aceitam tensores densos F32; tipos não suportados
    /// retornam [`BackendError::UnsupportedDType`].
    fn alloc(&mut self, shape: Shape, dtype: DType) -> Result<DeviceTensorId, BackendError>;

    /// Altera a forma lógica de um tensor sem mover os dados.
    ///
    /// A quantidade de elementos precisa ser preservada.
    fn reshape(&mut self, tensor: DeviceTensorId, shape: Shape) -> Result<(), BackendError>;

    /// Envia o conteúdo de `source` para um tensor previamente alocado.
    fn upload(&mut self, tensor: DeviceTensorId, source: &Tensor) -> Result<(), BackendError>;

    /// Obtém os tensores residentes do cache K/V de uma camada.
    ///
    /// O backend pode manter os buffers persistentes por `cache_id`, evitando
    /// reenviar o cache inteiro a cada forward. Na primeira utilização de uma
    /// camada, o conteúdo de `keys`/`values` é enviado quando `valid_positions`
    /// é maior que zero; nas utilizações seguintes o buffer existente é
    /// reutilizado. Retorna os identificadores de chaves e valores para uso nas
    /// demais operações do plano.
    fn attach_kv_cache(
        &mut self,
        cache_id: u64,
        layer: usize,
        keys: &Tensor,
        values: &Tensor,
        valid_positions: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), BackendError>;

    /// Copia uma linha da tabela de embedding para o tensor `output`.
    fn embedding(
        &mut self,
        table: &Tensor,
        token: usize,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Copia as linhas `tokens` da tabela de embedding para `output`.
    fn embedding_batch(
        &mut self,
        table: &Tensor,
        tokens: &[u32],
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra `output = weight * input` (vetor).
    fn mat_vec(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra `output = weight * input` (lote de vetores).
    fn mat_mul(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra RMSNorm de um vetor.
    fn rms_norm(
        &mut self,
        input: DeviceTensorId,
        weight: &Tensor,
        epsilon: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra RMSNorm linha a linha de um lote.
    fn rms_norm_batch(
        &mut self,
        input: DeviceTensorId,
        weight: &Tensor,
        epsilon: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra RoPE no lugar sobre um vetor de cabeças.
    fn rope(&mut self, input: DeviceTensorId, params: RopeParams) -> Result<(), BackendError>;

    /// Registra RoPE no lugar sobre um lote de tokens.
    fn rope_batch(&mut self, input: DeviceTensorId, params: RopeParams)
    -> Result<(), BackendError>;

    /// Registra SwiGLU elemento a elemento.
    fn swiglu(
        &mut self,
        gate: DeviceTensorId,
        up: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra soma elemento a elemento.
    fn add(
        &mut self,
        a: DeviceTensorId,
        b: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra a soma de um viés vetorial no lugar.
    fn add_bias_in_place(
        &mut self,
        input: DeviceTensorId,
        bias: &Tensor,
    ) -> Result<(), BackendError>;

    /// Acrescenta `count` posições de K/V ao cache residente.
    ///
    /// `keys` e `values` têm forma `[n_kv, capacity, head_dim]`; `k` e `v`
    /// têm forma `[n_kv, head_dim]` quando `count == 1` ou
    /// `[count, n_kv, head_dim]` caso contrário.
    fn append_kv(
        &mut self,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        k: DeviceTensorId,
        v: DeviceTensorId,
        position: usize,
        count: usize,
    ) -> Result<(), BackendError>;

    /// Registra atenção de uma query sobre o cache residente.
    fn attention(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        seq_len: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra atenção causal em lote sobre o cache residente.
    fn attention_batch(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        start_position: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra uma cópia de bytes entre dois tensores do dispositivo.
    ///
    /// Offsets e tamanho precisam ser múltiplos de 4 e caber nos buffers.
    fn copy_region(
        &mut self,
        source: DeviceTensorId,
        source_offset_bytes: usize,
        target: DeviceTensorId,
        target_offset_bytes: usize,
        size_bytes: usize,
    ) -> Result<(), BackendError>;

    /// Marca um tensor para leitura pelo host após [`commit`](Self::commit).
    fn request_readback(&mut self, tensor: DeviceTensorId) -> Result<(), BackendError>;

    /// Grava e submete todas as operações do plano em uma única submissão.
    fn commit(&mut self) -> Result<(), BackendError>;

    /// Lê um tensor marcado com [`request_readback`](Self::request_readback).
    ///
    /// Só pode ser chamado após [`commit`](Self::commit); `output` precisa ser
    /// denso e ter a mesma quantidade de elementos do tensor lido.
    fn read_output(
        &mut self,
        tensor: DeviceTensorId,
        output: &mut Tensor,
    ) -> Result<(), BackendError>;
}
