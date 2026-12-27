//! Mix e combine das hyper-connections em lote (prefill).
//!
//! Cada token do lote é independente no mix: a norma agrupada e a mistura com
//! gate rodam por token, mas as duas projeções (`down` e `up`) viram um
//! `mat_mul` só, que lê cada matriz uma vez para o lote inteiro.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::{HcInject, HcMixer, combine};
use crate::qwen4::math;

/// Buffers reutilizáveis do mix de hyper-connections em lote.
///
/// Todas as linhas estão em `[batch, ...]`; `lo_down` cobre a matriz combinada
/// (`low_rank + hc` linhas), `lo_plain` o down separado ou a cabeça, e
/// `inject` a matriz de injeção separada.
pub(crate) struct HcBatchScratch {
    n_embd: usize,
    hc: usize,
    low_rank: usize,
    batch: usize,
    xn: Tensor,
    gate: Tensor,
    lo: Tensor,
    lo_down: Tensor,
    lo_plain: Tensor,
    inject: Tensor,
}

impl HcBatchScratch {
    /// Aloca os buffers do mix para `batch` tokens e as dimensões do mixer.
    ///
    /// Erros: dimensão nula, produto que excede `usize` ou falha de alocação.
    pub(crate) fn new(
        n_embd: usize,
        hc: usize,
        low_rank: usize,
        batch: usize,
    ) -> Result<Self, ModelError> {
        if n_embd == 0 || hc == 0 || low_rank == 0 || batch == 0 {
            return Err(ModelError::InvalidConfig(
                "workspace HC em lote com dimensão zero",
            ));
        }
        let hc_dim = hc
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        let down_rows = low_rank
            .checked_add(hc)
            .ok_or(ModelError::InvalidConfig("posto baixo HC excede usize"))?;
        let zeros = |cols: usize| -> Result<Tensor, ModelError> {
            Ok(Tensor::zeros_f32(Shape::new(vec![batch, cols]))?)
        };
        Ok(Self {
            n_embd,
            hc,
            low_rank,
            batch,
            xn: zeros(hc_dim)?,
            gate: zeros(hc_dim)?,
            lo: zeros(low_rank)?,
            lo_down: zeros(down_rows)?,
            lo_plain: zeros(low_rank)?,
            inject: zeros(hc)?,
        })
    }

    // Confere se o workspace serve para um mixer e um lote com estas dimensões.
    fn matches(&self, mixer: &HcMixer, batch: usize) -> bool {
        self.n_embd == mixer.n_embd
            && self.hc == mixer.hc
            && self.low_rank == mixer.low_rank
            && self.batch == batch
    }
}

impl HcMixer {
    /// Executa o mix das `hc` correntes residuais para `batch` tokens.
    ///
    /// `residual` tem forma `[batch, hc * n_embd]` (layout por fluxo em cada
    /// linha); `mixed` recebe `[batch, n_embd]` e `inject_out`, quando o mixer
    /// tem injeção, `[batch, hc]`. O resultado por linha é o mesmo de
    /// [`Self::mix`]. Erros: formas inválidas, injeção ausente ou sobrando,
    /// workspace incompatível ou erro do backend.
    pub(crate) fn mix_batch(
        &self,
        backend: &dyn Backend,
        residual: &Tensor,
        mixed: &mut Tensor,
        inject_out: Option<&mut Tensor>,
        scratch: &mut HcBatchScratch,
    ) -> Result<(), ModelError> {
        let hc_dim = self.hc * self.n_embd;
        let batch = residual.shape().dims().first().copied().unwrap_or(0);
        if batch == 0
            || residual.shape().dims() != [batch, hc_dim]
            || mixed.shape().dims() != [batch, self.n_embd]
        {
            return Err(ModelError::InvalidConfig(
                "entrada ou saída HC em lote com dimensão inválida",
            ));
        }
        if !scratch.matches(self, batch) {
            return Err(ModelError::InvalidConfig(
                "workspace HC em lote incompatível com a camada",
            ));
        }
        let inject_out = match (inject_out, self.has_inject()) {
            (Some(buffer), true) if buffer.shape().dims() == [batch, self.hc] => Some(buffer),
            (None, false) => None,
            _ => {
                return Err(ModelError::InvalidConfig(
                    "injeção HC ausente ou com dimensão inválida",
                ));
            }
        };
        {
            let residual_data = residual
                .as_f32()
                .ok_or(ModelError::InvalidConfig("entrada HC deve ser F32"))?;
            let xn = scratch
                .xn
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("entrada HC deve ser F32"))?;
            for token in 0..batch {
                let start = token * hc_dim;
                math::grouped_rms_norm(
                    &residual_data[start..start + hc_dim],
                    &self.norm,
                    self.n_embd,
                    self.epsilon,
                    &mut xn[start..start + hc_dim],
                );
            }
        }
        let inv_hc = 1.0 / self.hc as f32;
        match &self.inject {
            HcInject::Combined => {
                backend.mat_mul(&self.down, &scratch.xn, &mut scratch.lo_down)?;
                let stride = self.low_rank + self.hc;
                {
                    let raw = scratch
                        .lo_down
                        .as_f32()
                        .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                    let lo = scratch
                        .lo
                        .as_f32_mut()
                        .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                    for token in 0..batch {
                        let source = &raw[token * stride..token * stride + self.low_rank];
                        let row = &mut lo[token * self.low_rank..(token + 1) * self.low_rank];
                        for (slot, &value) in row.iter_mut().zip(source) {
                            *slot = math::silu(value * inv_hc);
                        }
                    }
                }
                if let Some(buffer) = inject_out {
                    let data = buffer
                        .as_f32_mut()
                        .ok_or(ModelError::InvalidConfig("injeção HC deve ser F32"))?;
                    let raw = scratch
                        .lo_down
                        .as_f32()
                        .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                    for token in 0..batch {
                        let tail = &raw[token * stride + self.low_rank..token * stride + stride];
                        let row = &mut data[token * self.hc..(token + 1) * self.hc];
                        for (slot, &value) in row.iter_mut().zip(tail) {
                            *slot = value * inv_hc;
                        }
                    }
                }
            }
            HcInject::Separate(inject_weight) => {
                backend.mat_mul(&self.down, &scratch.xn, &mut scratch.lo_plain)?;
                backend.mat_mul(inject_weight, &scratch.xn, &mut scratch.inject)?;
                let raw = scratch
                    .lo_plain
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                let lo = scratch
                    .lo
                    .as_f32_mut()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                for token in 0..batch {
                    let source = &raw[token * self.low_rank..(token + 1) * self.low_rank];
                    let row = &mut lo[token * self.low_rank..(token + 1) * self.low_rank];
                    for (slot, &value) in row.iter_mut().zip(source) {
                        *slot = math::silu(value * inv_hc);
                    }
                }
                if let Some(buffer) = inject_out {
                    let data = buffer
                        .as_f32_mut()
                        .ok_or(ModelError::InvalidConfig("injeção HC deve ser F32"))?;
                    let raw_inject = scratch
                        .inject
                        .as_f32()
                        .ok_or(ModelError::InvalidConfig("injeção HC deve ser F32"))?;
                    for (slot, &value) in data.iter_mut().zip(raw_inject) {
                        *slot = value * inv_hc;
                    }
                }
            }
            HcInject::Absent => {
                backend.mat_mul(&self.down, &scratch.xn, &mut scratch.lo_plain)?;
                let raw = scratch
                    .lo_plain
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                let lo = scratch
                    .lo
                    .as_f32_mut()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                for token in 0..batch {
                    let source = &raw[token * self.low_rank..(token + 1) * self.low_rank];
                    let row = &mut lo[token * self.low_rank..(token + 1) * self.low_rank];
                    for (slot, &value) in row.iter_mut().zip(source) {
                        *slot = math::silu(value * inv_hc);
                    }
                }
            }
        }
        backend.mat_mul(&self.up, &scratch.lo, &mut scratch.gate)?;
        let xn = scratch
            .xn
            .as_f32()
            .ok_or(ModelError::InvalidConfig("entrada HC deve ser F32"))?;
        let gate = scratch
            .gate
            .as_f32()
            .ok_or(ModelError::InvalidConfig("gate HC deve ser F32"))?;
        let mixed_data = mixed
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("saída HC deve ser F32"))?;
        for token in 0..batch {
            let start = token * hc_dim;
            let out_start = token * self.n_embd;
            let xn_row = &xn[start..start + hc_dim];
            let gate_row = &gate[start..start + hc_dim];
            let out_row = &mut mixed_data[out_start..out_start + self.n_embd];
            #[cfg(target_arch = "x86_64")]
            if self.n_embd % 8 == 0 && super::super::simd::available() {
                // SAFETY: AVX2/FMA detectados, `n_embd` múltiplo de 8 e
                // `xn`/`gate` têm `hc * n_embd` valores por token.
                unsafe {
                    super::super::simd::sigmoid_mix(
                        xn_row,
                        gate_row,
                        self.hc,
                        self.n_embd,
                        inv_hc,
                        out_row,
                    );
                }
                continue;
            }
            for (feature, slot) in out_row.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for stream in 0..self.hc {
                    let index = stream * self.n_embd + feature;
                    sum += xn_row[index] * math::sigmoid(gate_row[index]);
                }
                *slot = sum * inv_hc;
            }
        }
        Ok(())
    }
}

/// Espalha a saída do bloco nas `hc` correntes residuais de `batch` tokens.
///
/// `residual` tem forma `[batch, hc * n_embd]`, `block` `[batch, n_embd]` e
/// `inject` `[batch, hc]`; cada linha equivale a uma chamada de [`combine`].
/// Erros: dimensões incompatíveis.
pub(crate) fn combine_batch(
    residual: &mut Tensor,
    block: &Tensor,
    inject: &Tensor,
    n_embd: usize,
) -> Result<(), ModelError> {
    let block_dims = block.shape().dims();
    let inject_dims = inject.shape().dims();
    let residual_dims = residual.shape().dims();
    if n_embd == 0 || block_dims.len() != 2 || inject_dims.len() != 2 {
        return Err(ModelError::InvalidConfig(
            "combine HC em lote com dimensão inválida",
        ));
    }
    let batch = block_dims[0];
    let hc = inject_dims[1];
    let hc_dim = hc
        .checked_mul(n_embd)
        .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
    if batch == 0
        || hc == 0
        || block_dims != [batch, n_embd]
        || residual_dims != [batch, hc_dim]
        || inject_dims != [batch, hc]
    {
        return Err(ModelError::InvalidConfig(
            "combine HC em lote com dimensão inválida",
        ));
    }
    let residual_data = residual
        .as_f32_mut()
        .ok_or(ModelError::InvalidConfig("residual HC deve ser F32"))?;
    let block_data = block
        .as_f32()
        .ok_or(ModelError::InvalidConfig("saída do bloco deve ser F32"))?;
    let inject_data = inject
        .as_f32()
        .ok_or(ModelError::InvalidConfig("injeção HC deve ser F32"))?;
    for token in 0..batch {
        let start = token * hc_dim;
        combine(
            &mut residual_data[start..start + hc_dim],
            &block_data[token * n_embd..(token + 1) * n_embd],
            &inject_data[token * hc..(token + 1) * hc],
            n_embd,
        )?;
    }
    Ok(())
}
