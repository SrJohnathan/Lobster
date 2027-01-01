//! Camada QSA no plano Vulkan (F3): projeções Q/K/V e do indexador, RMSNorm
//! por cabeça, IMRoPE por seções, escrita do KV em q4_0, chave crua/agrupada
//! do indexador, pontuação dos blocos, atenção sobre as células selecionadas,
//! gate sigmoide e projeção de saída.
//!
//! A camada gasta duas submissões: a primeira grava o estado do token e
//! pontua os blocos (as pontuações voltam ao host para a seleção, que é a
//! mesma do CPU); a segunda atende as células escolhidas e produz a saída.
//! As projeções têm versão em lote (`projections_batch`, `mat_mul`) para o
//! lote multi-token; normas/RoPE/KV/indexador seguem por token, em sequência
//! dentro do mesmo commit, e a pontuação é pulada quando a seleção é a
//! identidade sobre o prefixo (lote de verificação).

use lobster_core_backend::{DevicePlan, DeviceTensorId};

use crate::error::ModelError;

use super::super::qsa::{QsaLayer, imrope_table};
use super::alloc;

/// Resultado da primeira metade da camada no plano.
pub(crate) struct Prepared {
    /// Pontuações dos blocos completos, quando existem (`(posição+1)/kpool`).
    pub(crate) scores: Option<DeviceTensorId>,
    /// Query `[n_heads, head_dim]` já normalizada e com IMRoPE.
    pub(crate) query: DeviceTensorId,
    /// Gate `[n_heads, head_dim]` separado de `attn_q`.
    pub(crate) gate: DeviceTensorId,
}

/// Projeções brutas de um token para o miolo por token de [`finish_token`]:
/// `q_full` `[2 * head_dim * n_heads]`, `k`/`v` `[n_kv * head_dim]` e a chave
/// crua do indexador `[dim]`.
pub(crate) struct TokenProjections {
    pub(crate) q_full: DeviceTensorId,
    pub(crate) k: DeviceTensorId,
    pub(crate) v: DeviceTensorId,
    pub(crate) raw_key: DeviceTensorId,
}

/// Projeções brutas em lote (`[batch, ...]`), prontas para fatiar por token.
pub(crate) struct BatchProjections {
    pub(crate) q_full: DeviceTensorId,
    pub(crate) k: DeviceTensorId,
    pub(crate) v: DeviceTensorId,
    pub(crate) raw_keys: DeviceTensorId,
}

/// Gera a tabela `[cos[0..half], sin[0..half]]` do RoPE Neox na posição dada,
/// com os mesmos fatores de `math::rope_neox`.
fn neox_table(rope_dim: usize, theta: f32, position: usize) -> Vec<f32> {
    let half = rope_dim / 2;
    let theta_scale = theta.powf(-2.0 / rope_dim as f32);
    let mut current = position as f32;
    let mut factors = vec![0.0f32; rope_dim];
    for i in 0..half {
        let (sin, cos) = current.sin_cos();
        factors[i] = cos;
        factors[half + i] = sin;
        current *= theta_scale;
    }
    factors
}

// Envia uma tabela de RoPE `[dims]` ou `[1, rope_dim]` ao plano.
fn upload_table(
    plan: &mut dyn DevicePlan,
    dims: &[usize],
    factors: &[f32],
) -> Result<DeviceTensorId, ModelError> {
    let id = alloc(plan, dims)?;
    super::upload_f32(plan, id, dims, factors)?;
    Ok(id)
}

/// Projeções Q/K/V e a chave crua do indexador de um token por `mat_vec`.
fn project_token(
    plan: &mut dyn DevicePlan,
    layer: &QsaLayer,
    mixed: DeviceTensorId,
) -> Result<TokenProjections, ModelError> {
    let n_heads = layer.n_heads;
    let n_kv = layer.n_kv_heads;
    let head_dim = layer.head_dim;
    let kv_rows = n_kv * head_dim;
    let q_full = alloc(plan, &[2 * head_dim * n_heads])?;
    plan.mat_vec(&layer.q, mixed, q_full)?;
    let k = alloc(plan, &[kv_rows])?;
    plan.mat_vec(&layer.k, mixed, k)?;
    let v = alloc(plan, &[kv_rows])?;
    plan.mat_vec(&layer.v, mixed, v)?;
    let raw_key = alloc(plan, &[layer.indexer.dim()])?;
    plan.mat_vec(layer.indexer.k_proj(), mixed, raw_key)?;
    Ok(TokenProjections {
        q_full,
        k,
        v,
        raw_key,
    })
}

/// Projeções de `batch` tokens por `mat_mul` (o peso é lido uma vez para o
/// lote inteiro), no estilo Runner do Gemma 4.
pub(crate) fn projections_batch(
    plan: &mut dyn DevicePlan,
    layer: &QsaLayer,
    mixed: DeviceTensorId,
    batch: usize,
) -> Result<BatchProjections, ModelError> {
    let n_heads = layer.n_heads;
    let n_kv = layer.n_kv_heads;
    let head_dim = layer.head_dim;
    let kv_rows = n_kv * head_dim;
    let q_full = alloc(plan, &[batch, 2 * head_dim * n_heads])?;
    plan.mat_mul(&layer.q, mixed, q_full)?;
    let k = alloc(plan, &[batch, kv_rows])?;
    plan.mat_mul(&layer.k, mixed, k)?;
    let v = alloc(plan, &[batch, kv_rows])?;
    plan.mat_mul(&layer.v, mixed, v)?;
    let raw_keys = alloc(plan, &[batch, layer.indexer.dim()])?;
    plan.mat_mul(layer.indexer.k_proj(), mixed, raw_keys)?;
    Ok(BatchProjections {
        q_full,
        k,
        v,
        raw_keys,
    })
}

/// Fatia a linha `slot` de um tensor em lote `[batch, row]` para um tensor
/// de um token `[row]`.
pub(crate) fn slice_row(
    plan: &mut dyn DevicePlan,
    source: DeviceTensorId,
    slot: usize,
    row: usize,
) -> Result<DeviceTensorId, ModelError> {
    let out = alloc(plan, &[row])?;
    plan.copy_region(source, slot * row * 4, out, 0, row * 4)?;
    Ok(out)
}

/// Executa a primeira metade da camada QSA: projeções, normas, IMRoPE,
/// escrita do KV q4_0 e das chaves do indexador, e pontuação dos blocos.
///
/// `keys`/`values` são os buffers persistentes q4_0 da camada e
/// `raw`/`pooled` as chaves cruas e agrupadas do indexador. A posição precisa
/// ser menor que `capacity`. Erros: dimensões inválidas ou erro do plano.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    plan: &mut dyn DevicePlan,
    layer: &QsaLayer,
    mixed: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    raw: DeviceTensorId,
    pooled: DeviceTensorId,
    position: usize,
    capacity: usize,
) -> Result<Prepared, ModelError> {
    let projections = project_token(plan, layer, mixed)?;
    finish_token(
        plan,
        layer,
        projections,
        Some(mixed),
        keys,
        values,
        raw,
        pooled,
        position,
        capacity,
        true,
    )
}

/// Miolo por token da primeira metade: separa q/gate, normas, IMRoPE, escrita
/// do KV q4_0 e do indexador (crua sempre; agrupada ao fechar bloco) e, quando
/// `compute_scores`, a pontuação dos blocos a partir de `mixed` (a query do
/// indexador é projetada aqui, como no caminho de um token).
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_token(
    plan: &mut dyn DevicePlan,
    layer: &QsaLayer,
    projections: TokenProjections,
    mixed: Option<DeviceTensorId>,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    raw: DeviceTensorId,
    pooled: DeviceTensorId,
    position: usize,
    capacity: usize,
    compute_scores: bool,
) -> Result<Prepared, ModelError> {
    let n_heads = layer.n_heads;
    let n_kv = layer.n_kv_heads;
    let head_dim = layer.head_dim;
    let TokenProjections {
        q_full,
        k,
        v,
        raw_key,
    } = projections;
    // `attn_q` traz `[q | gate]` intercalados por cabeça; separa os dois.
    let head_bytes = head_dim * 4;
    let q = alloc(plan, &[n_heads, head_dim])?;
    plan.copy_rows(q_full, 0, 2 * head_bytes, q, 0, head_bytes, n_heads)?;
    let gate = alloc(plan, &[n_heads, head_dim])?;
    plan.copy_rows(
        q_full,
        head_bytes,
        2 * head_bytes,
        gate,
        0,
        head_bytes,
        n_heads,
    )?;
    plan.reshape(k, lobster_core_tensor::Shape::new(vec![n_kv, head_dim]))?;
    plan.rms_norm_heads(q, &layer.q_norm_tensor, head_dim, layer.rms_epsilon, q)?;
    plan.rms_norm_heads(k, &layer.k_norm_tensor, head_dim, layer.rms_epsilon, k)?;
    let positions = [position; 4];
    let table = imrope_table(
        layer.rope_dim,
        layer.rope_sections,
        positions,
        layer.rope_theta,
    )?;
    let table_id = upload_table(plan, &[1, layer.rope_dim], &table)?;
    plan.rope_table_partial(q, table_id, layer.rope_dim)?;
    plan.rope_table_partial(k, table_id, layer.rope_dim)?;
    plan.kv_write_q4_0(keys, values, k, v, n_kv, head_dim, capacity, position)?;

    let indexer = &layer.indexer;
    let dim = indexer.dim();
    let kpool = indexer.kpool();
    plan.copy_region(raw_key, 0, raw, position * dim * 4, dim * 4)?;
    if (position + 1) % kpool == 0 {
        let block = position / kpool;
        let first = block * kpool;
        let factors = neox_table(indexer.rope_dim(), indexer.theta(), first);
        let table_id = upload_table(plan, &[indexer.rope_dim()], &factors)?;
        plan.indexer_pool(
            raw,
            indexer.k_norm_tensor(),
            table_id,
            pooled,
            dim,
            kpool,
            first,
            block,
            indexer.rope_dim(),
            indexer.rms_epsilon(),
        )?;
    }
    let blocks = (position + 1) / kpool;
    let scores = if compute_scores && blocks > 0 {
        let mixed = mixed.ok_or(ModelError::InvalidConfig(
            "pontuação do indexador sem a entrada mista",
        ))?;
        let idx_heads = indexer.n_heads();
        let query = alloc(plan, &[idx_heads * dim])?;
        plan.mat_vec(indexer.q_proj(), mixed, query)?;
        plan.reshape(query, lobster_core_tensor::Shape::new(vec![idx_heads, dim]))?;
        plan.rms_norm_heads(
            query,
            indexer.q_norm_tensor(),
            dim,
            indexer.rms_epsilon(),
            query,
        )?;
        let factors = neox_table(indexer.rope_dim(), indexer.theta(), position);
        let table_id = upload_table(plan, &[1, indexer.rope_dim()], &factors)?;
        plan.rope_table_partial(query, table_id, indexer.rope_dim())?;
        let scores = alloc(plan, &[blocks])?;
        let scale = 1.0 / (dim as f32).sqrt();
        plan.indexer_score(query, pooled, idx_heads, dim, blocks, scale, scores)?;
        Some(scores)
    } else {
        None
    };
    Ok(Prepared {
        scores,
        query: q,
        gate,
    })
}

/// Seleciona as células atendidas a partir das pontuações dos blocos.
///
/// Mantém os `top_blocks` blocos de maior pontuação (empate pelo menor
/// índice) mais a cauda incompleta, com a lista ordenada e sem repetição —
/// mesma regra de `Indexer::select_cells_from_query`.
pub(crate) fn select_cells(
    scores: &[f32],
    top_blocks: usize,
    kpool: usize,
    position: usize,
) -> Vec<usize> {
    let blocks = scores.len();
    let mut order: Vec<usize> = (0..blocks).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let picked = order.len().min(top_blocks);
    let mut cells = Vec::with_capacity(picked * kpool + kpool);
    for &block in &order[..picked] {
        for member in 0..kpool {
            cells.push(block * kpool + member);
        }
    }
    for tail in blocks * kpool..=position {
        cells.push(tail);
    }
    cells.sort_unstable();
    cells
}

/// Executa a segunda metade da camada QSA: atenção sobre as células
/// selecionadas lendo K/V q4_0, gate sigmoide e projeção de saída.
///
/// `query` e `gate` vêm da primeira metade (`[n_heads, head_dim]`); `cells` é
/// um tensor F32 cujos bits são os índices `u32` das células. Devolve a saída
/// `[n_embd]` no dispositivo. Erros: dimensões inválidas ou erro do plano.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend(
    plan: &mut dyn DevicePlan,
    layer: &QsaLayer,
    query: DeviceTensorId,
    gate: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    cells: DeviceTensorId,
    capacity: usize,
) -> Result<DeviceTensorId, ModelError> {
    let n_heads = layer.n_heads;
    let head_dim = layer.head_dim;
    let head_values = n_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let attended = alloc(plan, &[head_values])?;
    plan.attention_selected_q4_0(
        query,
        keys,
        values,
        cells,
        n_heads,
        layer.n_kv_heads,
        head_dim,
        capacity,
        scale,
        attended,
    )?;
    finish_attend(plan, layer, attended, gate)
}

/// Como [`attend`], mas sobre o prefixo `0..n_cells` (seleção identidade,
/// sem lista de células no dispositivo).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_prefix(
    plan: &mut dyn DevicePlan,
    layer: &QsaLayer,
    query: DeviceTensorId,
    gate: DeviceTensorId,
    keys: DeviceTensorId,
    values: DeviceTensorId,
    n_cells: usize,
    capacity: usize,
) -> Result<DeviceTensorId, ModelError> {
    let n_heads = layer.n_heads;
    let head_dim = layer.head_dim;
    let head_values = n_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let attended = alloc(plan, &[head_values])?;
    plan.attention_prefix_q4_0(
        query,
        keys,
        values,
        n_cells,
        n_heads,
        layer.n_kv_heads,
        head_dim,
        capacity,
        scale,
        attended,
    )?;
    finish_attend(plan, layer, attended, gate)
}

// Aplica o gate sigmoide na saída da atenção e projeta para `n_embd`.
fn finish_attend(
    plan: &mut dyn DevicePlan,
    layer: &QsaLayer,
    attended: DeviceTensorId,
    gate: DeviceTensorId,
) -> Result<DeviceTensorId, ModelError> {
    let head_values = layer.n_heads * layer.head_dim;
    let gated = alloc(plan, &[head_values])?;
    plan.sigmoid_mul(attended, gate, gated)?;
    let out = alloc(plan, &[layer.n_embd])?;
    plan.mat_vec(&layer.output, gated, out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::select_cells;

    #[test]
    fn selecao_mantem_top_blocos_e_cauda() {
        // 5 blocos de 2 células + cauda 1 na posição 10 (blocos completos=5).
        let scores = [0.1f32, 0.9, 0.9, 0.2, 0.5];
        let cells = select_cells(&scores, 2, 2, 10);
        // Empate 1/2 fica com o menor índice: blocos 1 e 2 -> células 2..6,
        // mais a cauda 10.
        assert_eq!(cells, vec![2, 3, 4, 5, 10]);
    }

    #[test]
    fn selecao_sem_blocos_devolve_cauda() {
        assert_eq!(select_cells(&[], 4, 4, 2), vec![0, 1, 2]);
    }
}
