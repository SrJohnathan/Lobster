//! Camada QSA completa no plano Vulkan (F3): `mix` das hyper-connections,
//! metade de estado/pontuação (`qsa_plan::prepare`), seleção das células,
//! atenção/gate/saída (`qsa_plan::attend`), `combine` e `mix` da FFN.
//!
//! Enquanto todos os blocos completos do indexador cabem no `top_k` a seleção
//! é a identidade e a camada roda em uma submissão (`qsa_commit::single`);
//! acima disso a seleção acontece no host com as pontuações lidas do
//! dispositivo e a camada gasta duas submissões (`qsa_commit::two`). Da MoE, o
//! roteador e o especialista compartilhado rodam no plano (F4) e só os
//! especialistas roteados ficam no CPU; o combine dela fica adiado em
//! `pending` (ou é aplicado no host, quando a camada seguinte precisa do
//! residual).

use lobster_core_backend::Backend;

use crate::error::ModelError;

use super::super::blocks::AttentionWeights;
use super::super::cache::Qwen4Cache;
use super::super::hc;
use super::super::model::Qwen4Model;
use super::super::profile::{Section, Timer};
use super::super::qsa::QsaLayer;
use super::super::workspace::Qwen4Workspace;
use super::qsa_commit::{self, Downloaded};

/// Verifica se as camadas QSA do modelo podem rodar pelo plano: o cache do
/// host precisa guardar K/V em q4_0 (o formato dos buffers residentes).
pub(super) fn plan_supported(
    model: &Qwen4Model,
    cache: &mut Qwen4Cache,
) -> Result<bool, ModelError> {
    for (index, block) in model.weights.blocks.iter().enumerate() {
        if matches!(block.attn, AttentionWeights::Qsa(_))
            && !cache.qsa_mut(index)?.supports_device_q4_0()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Executa uma camada QSA inteira no plano e a MoE no CPU.
///
/// O combine adiado em `pending` é aplicado aqui, no host, antes de subir o
/// residual. No sucesso, `workspace.residual` fica com o residual após o
/// combine da atenção e o estado QSA da camada passa a existir só no
/// dispositivo.
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    model: &Qwen4Model,
    cpu: &dyn Backend,
    gpu: &dyn Backend,
    index: usize,
    layer: &QsaLayer,
    cache: &mut Qwen4Cache,
    workspace: &mut Qwen4Workspace,
    pending: &mut Option<(Vec<f32>, Vec<f32>)>,
    next_needs_host: bool,
) -> Result<(), ModelError> {
    let config = model.config();
    let n_embd = config.n_embd;
    let position = cache.position();
    let capacity = cache.capacity();
    let expected = (
        layer.n_kv_heads,
        layer.head_dim,
        layer.indexer.dim(),
        layer.indexer.kpool(),
    );
    if cache.dimensions() != expected {
        return Err(ModelError::CacheMismatch);
    }
    if position >= capacity {
        return Err(ModelError::ContextLengthExceeded { capacity });
    }
    if let Some((block_moe, inject)) = pending.take() {
        hc::combine(&mut workspace.residual, &block_moe, &inject, n_embd)?;
    }
    let block = &model.weights.blocks[index];
    let kpool = layer.indexer.kpool();
    let blocks = (position + 1) / kpool;
    let downloaded = {
        let _attn = Timer::start(Section::Attn);
        if blocks <= layer.indexer.top_blocks() {
            qsa_commit::single(
                model, gpu, index, layer, cache, workspace, position, capacity,
            )?
        } else {
            qsa_commit::two(
                model, gpu, index, layer, cache, workspace, position, capacity,
            )?
        }
    };
    cache.mark_qsa_layer_on_device(index);
    workspace.residual.copy_from_slice(&downloaded.residual);
    finish_moe(
        cpu,
        index,
        block,
        workspace,
        downloaded,
        next_needs_host,
        pending,
        n_embd,
    )
}

/// Roteia e executa a MoE da camada no CPU, soma o compartilhado e aplica (ou
/// adia) o combine da FFN.
#[allow(clippy::too_many_arguments)]
fn finish_moe(
    cpu: &dyn Backend,
    index: usize,
    block: &super::super::blocks::Qwen4Block,
    workspace: &mut Qwen4Workspace,
    downloaded: Downloaded,
    next_needs_host: bool,
    pending: &mut Option<(Vec<f32>, Vec<f32>)>,
    n_embd: usize,
) -> Result<(), ModelError> {
    let _moe = Timer::start(Section::Moe);
    {
        let _router = Timer::start(Section::MoeRouter);
        block
            .ffn
            .select_from_logits(&downloaded.router, &mut workspace.moe[index]);
    }
    block.ffn.forward_routed(
        cpu,
        &downloaded.mixed,
        &mut workspace.block,
        &mut workspace.moe[index],
    )?;
    let scale = block
        .ffn
        .shared_gate_scale(&downloaded.mixed)
        .ok_or(ModelError::InvalidConfig(
            "MoE sem especialista compartilhado",
        ))?;
    {
        let _shared = Timer::start(Section::MoeShared);
        block
            .ffn
            .accumulate_shared(&mut workspace.block, &downloaded.shared, scale);
    }
    drop(_moe);
    if next_needs_host {
        hc::combine(
            &mut workspace.residual,
            &workspace.block,
            &downloaded.inject_ffn,
            n_embd,
        )?;
    } else {
        *pending = Some((workspace.block.clone(), downloaded.inject_ffn));
    }
    Ok(())
}
