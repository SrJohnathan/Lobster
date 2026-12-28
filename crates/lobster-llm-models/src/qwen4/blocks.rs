//! Blocos do tronco Qwen4: a atenção escolhida pela camada e a FFN MoE.
//!
//! Cada camada do tronco tem uma atenção (QSA nas camadas completas, delta net
//! nas lineares), uma FFN MoE obrigatória e dois mixers de hyper-connections
//! (um antes da atenção, outro antes da FFN).

use lobster_llm_gguf::GgufSet;

use crate::error::ModelError;
use crate::moe::{ExpertStack, MoeLayer, SharedExpert};
use crate::weights::load_tensor;

use super::config::Qwen4Config;
use super::delta_net::DeltaNetLayer;
use super::hc::HcMixer;
use super::qsa::QsaLayer;

/// Atenção de um bloco do tronco, conforme `attention.recurrent_layers`.
pub(crate) enum AttentionWeights {
    /// Atenção completa com o indexador QSA.
    Qsa(Box<QsaLayer>),
    /// Atenção linear com o delta net.
    Delta(Box<DeltaNetLayer>),
}

/// Bloco completo do tronco: mixers HC, atenção e FFN MoE.
pub(crate) struct TrunkBlock {
    pub(crate) attn_mix: HcMixer,
    pub(crate) ffn_mix: HcMixer,
    pub(crate) attn: AttentionWeights,
    pub(crate) ffn: MoeLayer,
}

impl TrunkBlock {
    /// Carrega e valida um bloco do tronco a partir dos shards.
    ///
    /// A atenção é escolhida pela configuração: QSA quando a camada não é
    /// recorrente, delta net quando é. A FFN é sempre MoE, porque o
    /// `qwen4exp` exige `expert_count > 0`; arquivos com FFN densa não são
    /// suportados.
    ///
    /// # Errors
    ///
    /// Retorna erro para camada fora do tronco, tensor ausente, forma
    /// divergente, tipo não suportado ou peso inconsistente.
    pub(crate) fn load(
        set: &GgufSet,
        config: &Qwen4Config,
        layer: usize,
    ) -> Result<Self, ModelError> {
        if layer >= config.n_layers + config.nextn_predict_layers {
            return Err(ModelError::InvalidConfig("camada fora do tronco Qwen4"));
        }
        let attn_mix =
            super::weights::load_mixer(set, config, &format!("blk.{layer}.hc_attn"), true)?;
        let ffn_mix =
            super::weights::load_mixer(set, config, &format!("blk.{layer}.hc_ffn"), true)?;
        let attn = if config.is_recurrent(layer) {
            AttentionWeights::Delta(Box::new(DeltaNetLayer::load(set, config, layer)?))
        } else {
            AttentionWeights::Qsa(Box::new(QsaLayer::load(set, config, layer)?))
        };
        let ffn = load_moe(set, config, layer)?;
        Ok(Self {
            attn_mix,
            ffn_mix,
            attn,
            ffn,
        })
    }
}

/// Carrega a FFN MoE de uma camada: roteador, especialistas e compartilhado.
///
/// O roteador é denso `[n_expert, n_embd]`; `ffn_gate_exps`/`ffn_up_exps` são
/// pilhas `[expert_ff, n_embd]` por especialista e `ffn_down_exps` é
/// `[n_embd, expert_ff]`. O especialista compartilhado usa
/// `expert_shared_ff`. Os arquivos reais trazem gate e up separados (não o
/// tensor fundido `ffn_gate_up_exps`), que é o único formato aceito.
///
/// # Errors
///
/// Retorna erro para tensor ausente, forma divergente, tipo não suportado,
/// tipo denso onde se espera pilha quantizada ou gate compartilhado inválido.
pub(crate) fn load_moe(
    set: &GgufSet,
    config: &Qwen4Config,
    layer: usize,
) -> Result<MoeLayer, ModelError> {
    let n_embd = config.n_embd;
    let n_expert = config.n_expert;
    let ff = config.expert_ff;
    let shared_ff = config.expert_shared_ff;
    let name = |suffix: &str| format!("blk.{layer}.{suffix}");
    let router = load_tensor(set, &name("ffn_gate_inp.weight"), &[n_expert, n_embd])?;
    let gate_exps =
        ExpertStack::from_gguf(set, &name("ffn_gate_exps.weight"), [ff, n_embd], n_expert)?;
    let up_exps = ExpertStack::from_gguf(set, &name("ffn_up_exps.weight"), [ff, n_embd], n_expert)?;
    let down_exps =
        ExpertStack::from_gguf(set, &name("ffn_down_exps.weight"), [n_embd, ff], n_expert)?;
    let gate_inp = load_tensor(set, &name("ffn_gate_inp_shexp.weight"), &[n_embd])?.to_f32();
    let shared = SharedExpert {
        gate_inp,
        gate: load_tensor(set, &name("ffn_gate_shexp.weight"), &[shared_ff, n_embd])?,
        up: load_tensor(set, &name("ffn_up_shexp.weight"), &[shared_ff, n_embd])?,
        down: load_tensor(set, &name("ffn_down_shexp.weight"), &[n_embd, shared_ff])?,
    };
    MoeLayer::new(
        router,
        gate_exps,
        up_exps,
        down_exps,
        config.n_expert_used,
        MOE_WEIGHT_SCALE,
        Some(shared),
    )
}

/// Escala dos pesos MoE quando o arquivo não declara `expert_weights_scale`.
///
/// O `qwen4exp` não declara esse metadado; o llama.cpp usa 0 como "sem
/// escala" e o [`MoeLayer`] só a aplica quando é diferente de 0 e 1.
const MOE_WEIGHT_SCALE: f32 = 0.0;
