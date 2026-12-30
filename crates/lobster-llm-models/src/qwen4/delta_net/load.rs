//! Carga e validação dos pesos da camada de atenção linear (delta net).

use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufSet;

use super::super::config::Qwen4Config;
use super::{BetaAlphaWeights, DeltaNetLayer, QkvzWeights};
use crate::error::ModelError;
use crate::weights::load_tensor;

impl DeltaNetLayer {
    /// Carrega e valida os pesos de uma camada linear recorrente do tronco.
    ///
    /// `layer` precisa ser uma camada recorrente do tronco. Lê
    /// `attn_qkv_gate` (ou `attn_qkv` + `attn_gate`), `ssm_beta_alpha` (ou
    /// `ssm_beta` + `ssm_alpha`), `ssm_conv1d`, `ssm_dt.bias`, `ssm_a`,
    /// `ssm_norm` e `ssm_out`. Erros: camada inválida, tensor ausente, forma
    /// divergente ou tipo não suportado.
    pub fn load(set: &GgufSet, config: &Qwen4Config, layer: usize) -> Result<Self, ModelError> {
        if layer >= config.n_layers {
            return Err(ModelError::InvalidConfig(
                "camada delta net fora do tronco do modelo",
            ));
        }
        if !config.is_recurrent(layer) {
            return Err(ModelError::InvalidConfig(
                "camada delta net precisa ser de atenção linear",
            ));
        }
        let ssm = &config.ssm;
        let head_dim = ssm.state_size;
        let n_k_heads = ssm.group_count;
        let n_v_heads = ssm.time_step_rank;
        let key_dim = head_dim
            .checked_mul(n_k_heads)
            .ok_or(ModelError::InvalidConfig("dimensão SSM excede usize"))?;
        let value_dim = head_dim
            .checked_mul(n_v_heads)
            .ok_or(ModelError::InvalidConfig("dimensão SSM excede usize"))?;
        let channels = key_dim
            .checked_mul(2)
            .and_then(|size| size.checked_add(value_dim))
            .ok_or(ModelError::InvalidConfig("dimensão SSM excede usize"))?;
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let merged_qkvz = name("attn_qkv_gate.weight");
        let qkvz = if set.find_tensor(&merged_qkvz).is_some() {
            QkvzWeights::Merged(load_tensor(
                set,
                &merged_qkvz,
                &[channels + value_dim, config.n_embd],
            )?)
        } else {
            QkvzWeights::Separate {
                qkv: load_tensor(set, &name("attn_qkv.weight"), &[channels, config.n_embd])?,
                gate: load_tensor(set, &name("attn_gate.weight"), &[value_dim, config.n_embd])?,
            }
        };
        let merged_ba = name("ssm_beta_alpha.weight");
        let beta_alpha = if set.find_tensor(&merged_ba).is_some() {
            BetaAlphaWeights::Merged(load_tensor(
                set,
                &merged_ba,
                &[2 * n_v_heads, config.n_embd],
            )?)
        } else {
            BetaAlphaWeights::Separate {
                beta: load_tensor(set, &name("ssm_beta.weight"), &[n_v_heads, config.n_embd])?,
                alpha: load_tensor(set, &name("ssm_alpha.weight"), &[n_v_heads, config.n_embd])?,
            }
        };
        let conv1d = load_tensor(
            set,
            &name("ssm_conv1d.weight"),
            &[channels, ssm.conv_kernel],
        )?
        .to_f32();
        let dt = load_tensor(set, &name("ssm_dt.bias"), &[n_v_heads])?.to_f32();
        let ssm_a = load_tensor(set, &name("ssm_a"), &[n_v_heads])?.to_f32();
        let norm = load_tensor(set, &name("ssm_norm.weight"), &[head_dim])?.to_f32();
        let output = load_tensor(set, &name("ssm_out.weight"), &[config.n_embd, value_dim])?;
        Self::new(
            layer, config, qkvz, beta_alpha, conv1d, dt, ssm_a, norm, output,
        )
    }

    /// Monta e valida uma camada delta net a partir dos tensores carregados.
    ///
    /// Erros: camada inválida, dimensões SSM incompatíveis, formas
    /// divergentes ou parâmetros não finitos.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        layer: usize,
        config: &Qwen4Config,
        qkvz: QkvzWeights,
        beta_alpha: BetaAlphaWeights,
        conv1d: Vec<f32>,
        dt: Vec<f32>,
        ssm_a: Vec<f32>,
        norm: Vec<f32>,
        output: Tensor,
    ) -> Result<Self, ModelError> {
        if layer >= config.n_layers || !config.is_recurrent(layer) {
            return Err(ModelError::InvalidConfig("camada delta net inválida"));
        }
        let ssm = &config.ssm;
        let n_embd = config.n_embd;
        let head_dim = ssm.state_size;
        let n_k_heads = ssm.group_count;
        let n_v_heads = ssm.time_step_rank;
        if n_embd == 0
            || head_dim == 0
            || n_k_heads == 0
            || n_v_heads == 0
            || n_v_heads % n_k_heads != 0
            || ssm.conv_kernel == 0
            || !config.rms_epsilon.is_finite()
            || config.rms_epsilon <= 0.0
        {
            return Err(ModelError::InvalidConfig("dimensões delta net inválidas"));
        }
        let key_dim = head_dim
            .checked_mul(n_k_heads)
            .ok_or(ModelError::InvalidConfig("dimensão SSM excede usize"))?;
        let value_dim = head_dim
            .checked_mul(n_v_heads)
            .ok_or(ModelError::InvalidConfig("dimensão SSM excede usize"))?;
        let channels = key_dim
            .checked_mul(2)
            .and_then(|size| size.checked_add(value_dim))
            .ok_or(ModelError::InvalidConfig("dimensão SSM excede usize"))?;
        let qkvz_ok = match &qkvz {
            QkvzWeights::Merged(weight) => weight.shape().dims() == [channels + value_dim, n_embd],
            QkvzWeights::Separate { qkv, gate } => {
                qkv.shape().dims() == [channels, n_embd]
                    && gate.shape().dims() == [value_dim, n_embd]
            }
        };
        let beta_alpha_ok = match &beta_alpha {
            BetaAlphaWeights::Merged(weight) => weight.shape().dims() == [2 * n_v_heads, n_embd],
            BetaAlphaWeights::Separate { beta, alpha } => {
                beta.shape().dims() == [n_v_heads, n_embd]
                    && alpha.shape().dims() == [n_v_heads, n_embd]
            }
        };
        let conv_len = channels
            .checked_mul(ssm.conv_kernel)
            .ok_or(ModelError::InvalidConfig("kernel da conv excede usize"))?;
        let scalars_ok = conv1d.len() == conv_len
            && dt.len() == n_v_heads
            && ssm_a.len() == n_v_heads
            && norm.len() == head_dim
            && dt.iter().chain(&ssm_a).chain(&norm).all(|v| v.is_finite())
            && conv1d.iter().all(|v| v.is_finite());
        if !qkvz_ok || !beta_alpha_ok || !scalars_ok || output.shape().dims() != [n_embd, value_dim]
        {
            return Err(ModelError::InvalidConfig(
                "pesos da camada delta net inválidos",
            ));
        }
        let conv_tensor = Tensor::from_f32(Shape::new(vec![conv_len]), conv1d.clone())?;
        let dt_tensor = Tensor::from_f32(Shape::new(vec![n_v_heads]), dt.clone())?;
        let ssm_a_tensor = Tensor::from_f32(Shape::new(vec![n_v_heads]), ssm_a.clone())?;
        let norm_tensor = Tensor::from_f32(Shape::new(vec![head_dim]), norm.clone())?;
        Ok(Self {
            layer,
            n_embd,
            conv_kernel: ssm.conv_kernel,
            head_dim,
            n_k_heads,
            n_v_heads,
            rms_epsilon: config.rms_epsilon,
            key_dim,
            value_dim,
            channels,
            qkvz,
            beta_alpha,
            conv1d,
            dt,
            ssm_a,
            norm,
            conv_tensor,
            dt_tensor,
            ssm_a_tensor,
            norm_tensor,
            output,
        })
    }
}
