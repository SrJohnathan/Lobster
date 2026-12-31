//! Operações QSA no plano Vulkan (F3): RMSNorm por cabeça, RoPE tabular
//! parcial, escrita de K/V em q4_0, gate sigmoide, indexador (pontuação e
//! agrupamento de chaves) e atenção sobre células selecionadas, além dos
//! buffers persistentes do estado QSA de cada camada.

use std::collections::HashMap;

use lobster_core_backend::{BackendError, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::device::Context;
use crate::memory::exec_error;
use crate::plan::{
    DeviceQsaCache, DeviceQsaLayer, PendingUpload, VulkanPlan, push_persistent_tensor,
    push_persistent_tensor_with_dtype,
};
use crate::shader::ShaderKind;
use crate::validate::{expect_positive, to_u32};

/// Limite de bytes mantidos nos estados QSA persistentes (2 GiB).
const QSA_CACHE_BUDGET_BYTES: u64 = 2 << 30;

/// Máximo de células selecionadas aceito pela atenção q4_0 (limite da memória
/// compartilhada do shader: `top_k` + cauda incompleta).
const MAX_SELECTED_CELLS: usize = 2112;

// Converte valores F32 em bytes little-endian.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

// Exige um tensor F32 do plano com `len` elementos.
fn expect_f32(
    plan: &VulkanPlan<'_>,
    id: DeviceTensorId,
    op: &'static str,
    len: usize,
) -> Result<(), BackendError> {
    plan.expect_f32_len(id, op, len)
}

/// Registra RMSNorm por cabeça com gama compartilhada.
pub(super) fn rms_norm_heads(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    weight: &Tensor,
    head_dim: usize,
    epsilon: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "rms_norm_heads";
    if head_dim == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "head_dim",
        });
    }
    expect_positive(OP, "epsilon", epsilon)?;
    let total = plan.tensor(input, OP)?.len;
    if total == 0 || total % head_dim != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("entrada com {total} valores não é múltipla de head_dim ({head_dim})"),
        });
    }
    let heads = total / head_dim;
    expect_f32(plan, input, OP, total)?;
    expect_f32(plan, output, OP, total)?;
    super::expect_f32_vector(weight, OP, head_dim)?;
    let head_u32 = to_u32(OP, head_dim, "head_dim")?;
    let heads_u32 = to_u32(OP, heads, "cabeças")?;
    let mut params = [0u32; 16];
    params[0] = head_u32;
    params[1] = heads_u32;
    params[2] = epsilon.to_bits();
    let (weight_buffer, weight_size) = plan.context.resolve_weight(OP, weight)?;
    let input_buffer = plan.tensor(input, OP)?.buffer;
    let input_size = plan.tensor(input, OP)?.size;
    let output_buffer = plan.tensor(output, OP)?.buffer;
    let output_size = plan.tensor(output, OP)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        OP,
        ShaderKind::RmsNormHeads,
        [heads_u32, 1, 1],
        params,
        [input_buffer, weight_buffer, output_buffer, dummy],
        [input_size, weight_size, output_size, 4],
    )
}

/// Registra RoPE tabular parcial (primeiras `rope_dim` dimensões).
pub(super) fn rope_table_partial(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    table: DeviceTensorId,
    rope_dim: usize,
) -> Result<(), BackendError> {
    const OP: &str = "rope_table_partial";
    let dims = plan.tensor(input, OP)?.shape.dims().to_vec();
    let (batch, n_heads, head_dim) = match dims.len() {
        2 => (1usize, dims[0], dims[1]),
        3 => (dims[0], dims[1], dims[2]),
        rank => {
            return Err(BackendError::InvalidRank {
                op: OP,
                expected: "2 ([n_heads, head_dim]) ou 3 ([lote, n_heads, head_dim])",
                actual: rank,
            });
        }
    };
    if batch == 0 || n_heads == 0 || head_dim == 0 || rope_dim == 0 || rope_dim % 2 != 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "forma/rope_dim",
        });
    }
    if rope_dim > head_dim {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "rope_dim",
        });
    }
    expect_f32(plan, input, OP, batch * n_heads * head_dim)?;
    let table_dims = plan.tensor(table, OP)?.shape.dims().to_vec();
    if table_dims != [batch, rope_dim] {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "tabela com forma {table_dims:?}, esperada {:?}",
                [batch, rope_dim]
            ),
        });
    }
    expect_f32(plan, table, OP, batch * rope_dim)?;
    let half = rope_dim / 2;
    let total = batch
        .checked_mul(n_heads)
        .and_then(|value| value.checked_mul(half))
        .ok_or_else(|| exec_error(OP, "pares do RoPE excedem usize".to_owned()))?;
    let total_u32 = to_u32(OP, total, "pares do RoPE")?;
    let mut params = [0u32; 16];
    params[0] = to_u32(OP, batch, "lote")?;
    params[1] = to_u32(OP, n_heads, "n_heads")?;
    params[2] = to_u32(OP, head_dim, "head_dim")?;
    params[3] = to_u32(OP, rope_dim, "rope_dim")?;
    let data_buffer = plan.tensor(input, OP)?.buffer;
    let data_size = plan.tensor(input, OP)?.size;
    let table_buffer = plan.tensor(table, OP)?.buffer;
    let table_size = plan.tensor(table, OP)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        OP,
        ShaderKind::RopeTablePartial,
        [total_u32, 1, 1],
        params,
        [data_buffer, table_buffer, dummy, dummy],
        [data_size, table_size, 4, 4],
    )
}

/// Registra a escrita de K/V F32 no cache q4_0 na posição dada.
#[allow(clippy::too_many_arguments)]
pub(super) fn kv_write_q4_0(
    plan: &mut VulkanPlan<'_>,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    k: DeviceTensorId,
    v: DeviceTensorId,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    position: usize,
) -> Result<(), BackendError> {
    const OP: &str = "kv_write_q4_0";
    if n_kv == 0 || head_dim == 0 || capacity == 0 || head_dim % 64 != 0 || position >= capacity {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "n_kv/head_dim/capacity/position",
        });
    }
    let expected = [n_kv, capacity, head_dim];
    for (id, name) in [(keys, "keys"), (values, "values")] {
        let tensor = plan.tensor(id, OP)?;
        if tensor.dtype != DType::Q4_0 || tensor.shape.dims() != expected {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: format!(
                    "{name} precisa ser q4_0 {:?}, obtido {:?} {:?}",
                    expected,
                    tensor.dtype,
                    tensor.shape.dims()
                ),
            });
        }
    }
    let rows = n_kv * head_dim;
    expect_f32(plan, k, OP, rows)?;
    expect_f32(plan, v, OP, rows)?;
    let pairs = head_dim / 64;
    let groups = to_u32(OP, n_kv * pairs, "grupos")?;
    let mut params = [0u32; 16];
    params[0] = to_u32(OP, n_kv, "n_kv")?;
    params[1] = to_u32(OP, head_dim, "head_dim")?;
    params[2] = to_u32(OP, capacity, "capacity")?;
    params[3] = to_u32(OP, position, "position")?;
    let k_buffer = plan.tensor(k, OP)?.buffer;
    let k_size = plan.tensor(k, OP)?.size;
    let v_buffer = plan.tensor(v, OP)?.buffer;
    let v_size = plan.tensor(v, OP)?.size;
    let keys_buffer = plan.tensor(keys, OP)?.buffer;
    let keys_size = plan.tensor(keys, OP)?.size;
    let values_buffer = plan.tensor(values, OP)?.buffer;
    let values_size = plan.tensor(values, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::KvWriteQ4_0,
        [groups, 1, 1],
        params,
        [k_buffer, v_buffer, keys_buffer, values_buffer],
        [k_size, v_size, keys_size, values_size],
    )
}

/// Registra o gate sigmoide elemento a elemento.
pub(super) fn sigmoid_mul(
    plan: &mut VulkanPlan<'_>,
    input: DeviceTensorId,
    gate: DeviceTensorId,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "sigmoid_mul";
    let n = plan.tensor(input, OP)?.len;
    if n == 0 {
        return Err(BackendError::InvalidParameter { op: OP, name: "n" });
    }
    expect_f32(plan, input, OP, n)?;
    expect_f32(plan, gate, OP, n)?;
    expect_f32(plan, output, OP, n)?;
    let n_u32 = to_u32(OP, n, "n")?;
    let mut params = [0u32; 16];
    params[0] = n_u32;
    let input_buffer = plan.tensor(input, OP)?.buffer;
    let input_size = plan.tensor(input, OP)?.size;
    let gate_buffer = plan.tensor(gate, OP)?.buffer;
    let gate_size = plan.tensor(gate, OP)?.size;
    let output_buffer = plan.tensor(output, OP)?.buffer;
    let output_size = plan.tensor(output, OP)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        OP,
        ShaderKind::SigmoidMul,
        [n_u32.div_ceil(64), 1, 1],
        params,
        [input_buffer, gate_buffer, output_buffer, dummy],
        [input_size, gate_size, output_size, 4],
    )
}

/// Registra a pontuação dos blocos completos do indexador.
#[allow(clippy::too_many_arguments)]
pub(super) fn indexer_score(
    plan: &mut VulkanPlan<'_>,
    query: DeviceTensorId,
    pooled: DeviceTensorId,
    n_heads: usize,
    dim: usize,
    blocks: usize,
    scale: f32,
    scores: DeviceTensorId,
) -> Result<(), BackendError> {
    const OP: &str = "indexer_score";
    if n_heads == 0 || n_heads > 64 || dim == 0 || blocks == 0 || !scale.is_finite() {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "n_heads/dim/blocks/scale",
        });
    }
    let query_len = n_heads
        .checked_mul(dim)
        .ok_or_else(|| exec_error(OP, "consulta do indexador excede usize".to_owned()))?;
    expect_f32(plan, query, OP, query_len)?;
    let pooled_len = plan.tensor(pooled, OP)?.len;
    let needed = blocks
        .checked_mul(dim)
        .ok_or_else(|| exec_error(OP, "blocos do indexador excedem usize".to_owned()))?;
    if pooled_len < needed || pooled_len % dim != 0 {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "chaves agrupadas com {pooled_len} valores não cobrem {blocks} blocos de {dim}"
            ),
        });
    }
    expect_f32(plan, pooled, OP, pooled_len)?;
    expect_f32(plan, scores, OP, blocks)?;
    let mut params = [0u32; 16];
    params[0] = to_u32(OP, n_heads, "n_heads")?;
    params[1] = to_u32(OP, dim, "dim")?;
    params[2] = to_u32(OP, blocks, "blocks")?;
    params[3] = scale.to_bits();
    let query_buffer = plan.tensor(query, OP)?.buffer;
    let query_size = plan.tensor(query, OP)?.size;
    let pooled_buffer = plan.tensor(pooled, OP)?.buffer;
    let pooled_size = plan.tensor(pooled, OP)?.size;
    let scores_buffer = plan.tensor(scores, OP)?.buffer;
    let scores_size = plan.tensor(scores, OP)?.size;
    let dummy = plan.context.dummy_buffer;
    plan.push_dispatch(
        OP,
        ShaderKind::IndexerScore,
        [to_u32(OP, blocks, "blocks")?, 1, 1],
        params,
        [query_buffer, pooled_buffer, scores_buffer, dummy],
        [query_size, pooled_size, scores_size, 4],
    )
}

/// Registra o fechamento de um bloco do indexador (média, RMSNorm e RoPE).
#[allow(clippy::too_many_arguments)]
pub(super) fn indexer_pool(
    plan: &mut VulkanPlan<'_>,
    raw: DeviceTensorId,
    weight: &Tensor,
    table: DeviceTensorId,
    pooled: DeviceTensorId,
    dim: usize,
    kpool: usize,
    first: usize,
    block: usize,
    rope_dim: usize,
    epsilon: f32,
) -> Result<(), BackendError> {
    const OP: &str = "indexer_pool";
    // Limite da memória de grupo do shader (`means` tem 256 posições).
    const MAX_DIM: usize = 256;
    if dim == 0
        || dim > MAX_DIM
        || kpool == 0
        || rope_dim == 0
        || rope_dim % 2 != 0
        || rope_dim > dim
    {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "dim/kpool/rope_dim",
        });
    }
    expect_positive(OP, "epsilon", epsilon)?;
    let raw_len = plan.tensor(raw, OP)?.len;
    if raw_len % dim != 0 || first + kpool > raw_len / dim {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("chave crua com {raw_len} valores não cobre {first}+{kpool} de {dim}"),
        });
    }
    expect_f32(plan, raw, OP, raw_len)?;
    let pooled_len = plan.tensor(pooled, OP)?.len;
    if pooled_len % dim != 0 || block >= pooled_len / dim {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!("chave agrupada com {pooled_len} valores não tem o bloco {block}"),
        });
    }
    expect_f32(plan, pooled, OP, pooled_len)?;
    super::expect_f32_vector(weight, OP, dim)?;
    expect_f32(plan, table, OP, rope_dim)?;
    let mut params = [0u32; 16];
    params[0] = to_u32(OP, dim, "dim")?;
    params[1] = to_u32(OP, kpool, "kpool")?;
    params[2] = to_u32(OP, first, "first")?;
    params[3] = to_u32(OP, rope_dim, "rope_dim")?;
    params[4] = epsilon.to_bits();
    // Mesma constante de `Indexer::record_key` no host.
    params[5] = (1.0f32 / kpool as f32).to_bits();
    params[6] = to_u32(OP, block, "block")?;
    let (weight_buffer, weight_size) = plan.context.resolve_weight(OP, weight)?;
    let raw_buffer = plan.tensor(raw, OP)?.buffer;
    let raw_size = plan.tensor(raw, OP)?.size;
    let table_buffer = plan.tensor(table, OP)?.buffer;
    let table_size = plan.tensor(table, OP)?.size;
    let pooled_buffer = plan.tensor(pooled, OP)?.buffer;
    let pooled_size = plan.tensor(pooled, OP)?.size;
    plan.push_dispatch(
        OP,
        ShaderKind::IndexerPool,
        [1, 1, 1],
        params,
        [raw_buffer, weight_buffer, table_buffer, pooled_buffer],
        [raw_size, weight_size, table_size, pooled_size],
    )
}

/// Origem das células atendidas pela atenção q4_0.
enum CellsSource {
    /// Lista de índices u32 armazenada em um tensor F32 do plano.
    List(DeviceTensorId),
    /// Prefixo `0..n` (seleção identidade), sem lista no dispositivo.
    Prefix(usize),
}

/// Registra a atenção sobre células selecionadas lendo K/V q4_0.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_selected_q4_0(
    plan: &mut VulkanPlan<'_>,
    query: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    cells: DeviceTensorId,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    scale: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    attention_q4_0_impl(
        plan,
        "attention_selected_q4_0",
        query,
        keys,
        values,
        CellsSource::List(cells),
        n_heads,
        n_kv,
        head_dim,
        capacity,
        scale,
        output,
    )
}

/// Registra a atenção sobre o prefixo `0..n_cells` lendo K/V q4_0.
///
/// Usado quando todos os blocos completos do indexador cabem no `top_k` e a
/// seleção de células é a identidade: as células atendidas são exatamente as
/// `n_cells` primeiras posições, sem lista de índices no dispositivo.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_prefix_q4_0(
    plan: &mut VulkanPlan<'_>,
    query: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    n_cells: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    scale: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    attention_q4_0_impl(
        plan,
        "attention_prefix_q4_0",
        query,
        keys,
        values,
        CellsSource::Prefix(n_cells),
        n_heads,
        n_kv,
        head_dim,
        capacity,
        scale,
        output,
    )
}

/// Implementação comum de [`attention_selected_q4_0`] e
/// [`attention_prefix_q4_0`]: valida formas e registra o despacho, com o modo
/// das células em `p[6]` (0 = lista, 1 = prefixo).
#[allow(clippy::too_many_arguments)]
fn attention_q4_0_impl(
    plan: &mut VulkanPlan<'_>,
    op: &'static str,
    query: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    cells: CellsSource,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    scale: f32,
    output: DeviceTensorId,
) -> Result<(), BackendError> {
    if n_heads == 0 || n_kv == 0 || n_heads % n_kv != 0 || head_dim == 0 || head_dim % 32 != 0 {
        return Err(BackendError::InvalidParameter {
            op,
            name: "n_heads/n_kv/head_dim",
        });
    }
    if capacity == 0 || !scale.is_finite() {
        return Err(BackendError::InvalidParameter {
            op,
            name: "capacity/scale",
        });
    }
    let expected = [n_kv, capacity, head_dim];
    for (id, name) in [(keys, "keys"), (values, "values")] {
        let tensor = plan.tensor(id, op)?;
        if tensor.dtype != DType::Q4_0 || tensor.shape.dims() != expected {
            return Err(BackendError::ShapeMismatch {
                op,
                detail: format!(
                    "{name} precisa ser q4_0 {:?}, obtido {:?} {:?}",
                    expected,
                    tensor.dtype,
                    tensor.shape.dims()
                ),
            });
        }
    }
    let q_len = n_heads * head_dim;
    expect_f32(plan, query, op, q_len)?;
    expect_f32(plan, output, op, q_len)?;
    let (n_cells, cells_buffer, cells_size, mode) = match cells {
        CellsSource::List(id) => {
            let tensor = plan.tensor(id, op)?;
            let len = tensor.len;
            if len == 0 || len > MAX_SELECTED_CELLS {
                return Err(BackendError::InvalidParameter {
                    op,
                    name: "n_cells",
                });
            }
            expect_f32(plan, id, op, len)?;
            (len, tensor.buffer, tensor.size, 0u32)
        }
        CellsSource::Prefix(n) => {
            if n == 0 || n > MAX_SELECTED_CELLS {
                return Err(BackendError::InvalidParameter {
                    op,
                    name: "n_cells",
                });
            }
            (n, plan.context.dummy_buffer, 4u64, 1u32)
        }
    };
    let mut params = [0u32; 16];
    params[0] = to_u32(op, n_heads, "n_heads")?;
    params[1] = to_u32(op, n_kv, "n_kv")?;
    params[2] = to_u32(op, head_dim, "head_dim")?;
    params[3] = to_u32(op, capacity, "capacity")?;
    params[4] = to_u32(op, n_cells, "n_cells")?;
    params[5] = scale.to_bits();
    params[6] = mode;
    let mut buffers = [plan.context.dummy_buffer; ShaderKind::OPERAND_SLOTS];
    let mut sizes = [4u64; ShaderKind::OPERAND_SLOTS];
    for (slot, id) in [query, keys, values, output].into_iter().enumerate() {
        let slot = if slot < 3 { slot } else { 4 };
        buffers[slot] = plan.tensor(id, op)?.buffer;
        sizes[slot] = plan.tensor(id, op)?.size;
    }
    buffers[3] = cells_buffer;
    sizes[3] = cells_size;
    plan.push_dispatch_full(
        op,
        ShaderKind::AttentionSelectedQ4_0,
        [to_u32(op, n_heads, "n_heads")?, 1, 1],
        params,
        buffers,
        sizes,
    )
}

/// Obtém ou cria os buffers persistentes do estado QSA de uma camada.
///
/// Na criação (ou quando `upload` é verdadeiro) as `valid_positions` primeiras
/// posições de K/V q4_0, chaves cruas e blocos agrupados completos são
/// enviadas ao dispositivo (nesse caso `raw`/`pooled` precisam ter os
/// tamanhos completos do cache); em reuso sem `upload` os buffers existentes
/// são mantidos (o dispositivo é a cópia válida) e as fatias do host podem
/// vir vazias.
#[allow(clippy::too_many_arguments)]
pub(super) fn attach_qsa_state(
    plan: &mut VulkanPlan<'_>,
    cache_id: u64,
    layer: usize,
    keys: &Tensor,
    values: &Tensor,
    raw: &[f32],
    pooled: &[f32],
    index_dim: usize,
    kpool: usize,
    valid_positions: usize,
    upload: bool,
) -> Result<
    (
        DeviceTensorId,
        DeviceTensorId,
        DeviceTensorId,
        DeviceTensorId,
    ),
    BackendError,
> {
    const OP: &str = "device_plan.attach_qsa_state";
    if keys.dtype() != DType::Q4_0 || values.dtype() != DType::Q4_0 {
        return Err(BackendError::UnsupportedDType {
            op: OP,
            dtype: if keys.dtype() != DType::Q4_0 {
                keys.dtype()
            } else {
                values.dtype()
            },
        });
    }
    let dims = keys.shape().dims().to_vec();
    if dims.len() != 3 || values.shape().dims() != dims {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: format!(
                "cache K/V q4_0 precisa de forma 3D igual, obtido {:?} e {:?}",
                keys.shape().dims(),
                values.shape().dims()
            ),
        });
    }
    let (n_kv, capacity, head_dim) = (dims[0], dims[1], dims[2]);
    if n_kv == 0 || capacity == 0 || head_dim == 0 || head_dim % 64 != 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "shape",
        });
    }
    if index_dim == 0 || kpool == 0 {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "index_dim/kpool",
        });
    }
    let max_blocks = capacity.div_ceil(kpool);
    // Na leitura de volta (`upload == false`) os buffers do dispositivo já
    // mandam e as fatias do host não são consultadas.
    if upload && (raw.len() != capacity * index_dim || pooled.len() != max_blocks * index_dim) {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "chaves do indexador inconsistentes com a capacidade".to_owned(),
        });
    }
    if valid_positions > capacity {
        return Err(BackendError::InvalidParameter {
            op: OP,
            name: "valid_positions",
        });
    }
    let keys_data = keys.as_bytes().ok_or(BackendError::UnsupportedDType {
        op: OP,
        dtype: keys.dtype(),
    })?;
    let values_data = values.as_bytes().ok_or(BackendError::UnsupportedDType {
        op: OP,
        dtype: values.dtype(),
    })?;
    let row_bytes = (head_dim / 32) * 18;
    let keys_size = u64::try_from(keys_data.len())
        .map_err(|_| exec_error(OP, "tamanho do KV excede u64".to_owned()))?;
    if keys_data.len() != n_kv * capacity * row_bytes || values_data.len() != keys_data.len() {
        return Err(BackendError::ShapeMismatch {
            op: OP,
            detail: "bytes do KV q4_0 inconsistentes com a forma".to_owned(),
        });
    }
    let raw_size = u64::try_from(capacity * index_dim * 4)
        .map_err(|_| exec_error(OP, "chaves cruas excedem u64".to_owned()))?;
    let pooled_size = u64::try_from(max_blocks * index_dim * 4)
        .map_err(|_| exec_error(OP, "chaves agrupadas excedem u64".to_owned()))?;
    let clock = plan.context.device_kv_clock.saturating_add(1).max(1);
    plan.context.device_kv_clock = clock;
    let existing = plan
        .context
        .device_qsa_caches
        .get(&cache_id)
        .and_then(|cache| cache.layers.get(&layer))
        .map(|stored| {
            (
                stored.keys.buffer,
                stored.keys.size,
                stored.values.buffer,
                stored.values.size,
                stored.raw.buffer,
                stored.raw.size,
                stored.pooled.buffer,
                stored.pooled.size,
                stored.n_kv,
                stored.capacity,
                stored.head_dim,
                stored.index_dim,
                stored.max_blocks,
            )
        });
    let handles = if let Some((
        keys_buffer,
        stored_keys,
        values_buffer,
        stored_values,
        raw_buffer,
        stored_raw,
        pooled_buffer,
        stored_pooled,
        stored_n_kv,
        stored_capacity,
        stored_head_dim,
        stored_index_dim,
        stored_max_blocks,
    )) = existing
    {
        if stored_n_kv != n_kv
            || stored_capacity != capacity
            || stored_head_dim != head_dim
            || stored_index_dim != index_dim
            || stored_max_blocks != max_blocks
        {
            return Err(BackendError::ShapeMismatch {
                op: OP,
                detail: "estado QSA persistente existente tem forma incompatível".to_owned(),
            });
        }
        if let Some(cache) = plan.context.device_qsa_caches.get_mut(&cache_id) {
            cache.last_use = clock;
        }
        (
            keys_buffer,
            stored_keys,
            values_buffer,
            stored_values,
            raw_buffer,
            stored_raw,
            pooled_buffer,
            stored_pooled,
        )
    } else {
        if !upload {
            return Err(exec_error(
                OP,
                "estado QSA ausente no dispositivo e sem estado do host".to_owned(),
            ));
        }
        let keys_alloc = plan.context.allocate_persistent(OP, keys_size)?;
        let values_alloc = match plan.context.allocate_persistent(OP, keys_size) {
            Ok(alloc) => alloc,
            Err(err) => {
                plan.context.release_alloc(keys_alloc);
                return Err(err);
            }
        };
        let raw_alloc = match plan.context.allocate_persistent(OP, raw_size) {
            Ok(alloc) => alloc,
            Err(err) => {
                plan.context.release_alloc(keys_alloc);
                plan.context.release_alloc(values_alloc);
                return Err(err);
            }
        };
        let pooled_alloc = match plan.context.allocate_persistent(OP, pooled_size) {
            Ok(alloc) => alloc,
            Err(err) => {
                plan.context.release_alloc(keys_alloc);
                plan.context.release_alloc(values_alloc);
                plan.context.release_alloc(raw_alloc);
                return Err(err);
            }
        };
        let handles = (
            keys_alloc.buffer,
            keys_alloc.size,
            values_alloc.buffer,
            values_alloc.size,
            raw_alloc.buffer,
            raw_alloc.size,
            pooled_alloc.buffer,
            pooled_alloc.size,
        );
        let layer_bytes = keys_alloc
            .size
            .saturating_add(values_alloc.size)
            .saturating_add(raw_alloc.size)
            .saturating_add(pooled_alloc.size);
        {
            let cache = plan
                .context
                .device_qsa_caches
                .entry(cache_id)
                .or_insert_with(|| DeviceQsaCache {
                    layers: HashMap::new(),
                    bytes: 0,
                    last_use: clock,
                });
            cache.last_use = clock;
            cache.bytes = cache.bytes.saturating_add(layer_bytes);
            cache.layers.insert(
                layer,
                DeviceQsaLayer {
                    keys: keys_alloc,
                    values: values_alloc,
                    raw: raw_alloc,
                    pooled: pooled_alloc,
                    n_kv,
                    capacity,
                    head_dim,
                    index_dim,
                    max_blocks,
                },
            );
        }
        plan.context.device_qsa_cache_bytes = plan
            .context
            .device_qsa_cache_bytes
            .saturating_add(layer_bytes);
        plan.context.evict_qsa_caches(cache_id);
        handles
    };
    if upload && valid_positions > 0 {
        let prefix = valid_positions * row_bytes;
        for kv in 0..n_kv {
            let offset = kv * capacity * row_bytes;
            plan.uploads.push(PendingUpload {
                target: handles.0,
                size: prefix as u64,
                target_offset: offset as u64,
                data: keys_data[offset..offset + prefix].to_vec(),
            });
            plan.uploads.push(PendingUpload {
                target: handles.2,
                size: prefix as u64,
                target_offset: offset as u64,
                data: values_data[offset..offset + prefix].to_vec(),
            });
        }
        let raw_prefix = valid_positions * index_dim;
        plan.uploads.push(PendingUpload {
            target: handles.4,
            size: (raw_prefix * 4) as u64,
            target_offset: 0,
            data: f32_bytes(&raw[..raw_prefix]),
        });
        let blocks = valid_positions / kpool;
        if blocks > 0 {
            let pooled_prefix = blocks * index_dim;
            plan.uploads.push(PendingUpload {
                target: handles.6,
                size: (pooled_prefix * 4) as u64,
                target_offset: 0,
                data: f32_bytes(&pooled[..pooled_prefix]),
            });
        }
    }
    let kv_shape = Shape::new(vec![n_kv, capacity, head_dim]);
    let kv_len = n_kv * capacity * head_dim;
    let keys_id = push_persistent_tensor_with_dtype(
        plan,
        handles.0,
        handles.1,
        kv_shape.clone(),
        kv_len,
        DType::Q4_0,
        OP,
    )?;
    let values_id = push_persistent_tensor_with_dtype(
        plan,
        handles.2,
        handles.3,
        kv_shape,
        kv_len,
        DType::Q4_0,
        OP,
    )?;
    let raw_id = push_persistent_tensor(
        plan,
        handles.4,
        handles.5,
        Shape::new(vec![capacity, index_dim]),
        capacity * index_dim,
        OP,
    )?;
    let pooled_id = push_persistent_tensor(
        plan,
        handles.6,
        handles.7,
        Shape::new(vec![max_blocks, index_dim]),
        max_blocks * index_dim,
        OP,
    )?;
    Ok((keys_id, values_id, raw_id, pooled_id))
}

impl Context {
    /// Remove estados QSA menos usados até caber no orçamento, preservando o
    /// cache atualmente em uso.
    pub(crate) fn evict_qsa_caches(&mut self, keep: u64) {
        while self.device_qsa_cache_bytes > QSA_CACHE_BUDGET_BYTES {
            let Some(oldest) = self
                .device_qsa_caches
                .iter()
                .filter(|(id, _)| **id != keep)
                .min_by_key(|(_, cache)| cache.last_use)
                .map(|(&id, _)| id)
            else {
                break;
            };
            let Some(cache) = self.device_qsa_caches.remove(&oldest) else {
                break;
            };
            self.device_qsa_cache_bytes = self.device_qsa_cache_bytes.saturating_sub(cache.bytes);
            for (_, layer) in cache.layers {
                self.release_alloc(layer.keys);
                self.release_alloc(layer.values);
                self.release_alloc(layer.raw);
                self.release_alloc(layer.pooled);
            }
        }
    }
}
