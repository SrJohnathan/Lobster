//! Hyper-connections: mix (norm agrupada, posto baixo, gate e média) e combine.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

use crate::error::ModelError;

use super::math;

mod batch;
mod scratch;
pub(crate) use batch::{HcBatchScratch, combine_batch};
pub(crate) use scratch::HcScratch;

/// Forma como a injeção das hyper-connections vem no arquivo.
pub(crate) enum HcInject {
    /// `*_down_inject`: matriz combinada `[low_rank + hc, hc_dim]`, com a
    /// injeção nas últimas `hc` linhas.
    Combined,
    /// `*_down` com `low_rank` linhas e `*_inject` separado `[hc, hc_dim]`.
    Separate(Tensor),
    /// Sem injeção (cabeça final `output_hc_*`).
    Absent,
}

/// Referência à forma da injeção de um mixer HC, para o plano Vulkan.
pub(crate) enum HcInjectRef<'a> {
    /// `*_down_inject`: injeção nas últimas `hc` linhas de `down`.
    Combined,
    /// Matriz separada `[hc, hc_dim]`.
    Separate(&'a Tensor),
    /// Sem injeção (cabeça final).
    Absent,
}

/// Pesos de um mixer de hyper-connections.
pub(crate) struct HcMixer {
    n_embd: usize,
    hc: usize,
    low_rank: usize,
    epsilon: f32,
    /// Gama da RMSNorm agrupada, layout por fluxo `[hc * n_embd]`.
    norm: Vec<f32>,
    /// A mesma gama como tensor F32 `[hc * n_embd]` para o plano Vulkan.
    norm_tensor: Tensor,
    /// Matriz `[low_rank + hc, hc_dim]` (combinada) ou `[low_rank, hc_dim]`.
    down: Tensor,
    inject: HcInject,
    /// Matriz `[hc_dim, low_rank]`.
    up: Tensor,
}

impl HcMixer {
    /// Monta e valida um mixer de hyper-connections.
    ///
    /// `norm` tem `hc * n_embd` gamas já dobradas (1 + w) pelo conversor; `down`
    /// tem `low_rank + hc` linhas quando `inject` é [`HcInject::Combined`], e
    /// `low_rank` linhas nos demais casos; `up` é `[hc * n_embd, low_rank]`.
    /// Erros: dimensões incompatíveis, gama com valor não finito ou epsilon
    /// inválido.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        n_embd: usize,
        hc: usize,
        low_rank: usize,
        epsilon: f32,
        norm: Vec<f32>,
        down: Tensor,
        inject: HcInject,
        up: Tensor,
    ) -> Result<Self, ModelError> {
        let hc_dim = hc
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        if n_embd == 0 || hc <= 1 || low_rank == 0 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ModelError::InvalidConfig(
                "hyper-connections com dimensão inválida",
            ));
        }
        if norm.len() != hc_dim || norm.iter().any(|value| !value.is_finite()) {
            return Err(ModelError::InvalidConfig(
                "norma HC com dimensão ou valor inválido",
            ));
        }
        let down_rows = match &inject {
            HcInject::Combined => low_rank
                .checked_add(hc)
                .ok_or(ModelError::InvalidConfig("posto baixo HC excede usize"))?,
            HcInject::Separate(tensor) => {
                if tensor.shape().dims() != [hc, hc_dim] {
                    return Err(ModelError::InvalidConfig(
                        "matriz de injeção HC com forma inválida",
                    ));
                }
                low_rank
            }
            HcInject::Absent => low_rank,
        };
        if down.shape().dims() != [down_rows, hc_dim] || up.shape().dims() != [hc_dim, low_rank] {
            return Err(ModelError::InvalidConfig("matrizes HC com forma inválida"));
        }
        let norm_tensor = Tensor::from_f32(Shape::new(vec![hc_dim]), norm.clone())?;
        Ok(Self {
            n_embd,
            hc,
            low_rank,
            epsilon,
            norm,
            norm_tensor,
            down,
            inject,
            up,
        })
    }

    /// Indica se o mixer produz pesos de injeção.
    pub(crate) fn has_inject(&self) -> bool {
        !matches!(self.inject, HcInject::Absent)
    }

    /// Dimensão do embedding (largura de cada corrente residual).
    pub(crate) fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// Número de correntes residuais.
    pub(crate) fn hc(&self) -> usize {
        self.hc
    }

    /// Posto baixo do mixer.
    pub(crate) fn low_rank(&self) -> usize {
        self.low_rank
    }

    /// Epsilon da RMSNorm agrupada.
    pub(crate) fn epsilon(&self) -> f32 {
        self.epsilon
    }

    /// Gama da RMSNorm agrupada como vetor F32 `[hc * n_embd]`.
    pub(crate) fn norm_tensor(&self) -> &Tensor {
        &self.norm_tensor
    }

    /// Matriz `down`: `[low_rank + hc, hc_dim]` (combinada) ou
    /// `[low_rank, hc_dim]`.
    pub(crate) fn down_weight(&self) -> &Tensor {
        &self.down
    }

    /// Matriz `up` `[hc_dim, low_rank]`.
    pub(crate) fn up_weight(&self) -> &Tensor {
        &self.up
    }

    /// Forma da injeção deste mixer, para o caminho de plano.
    pub(crate) fn inject_ref(&self) -> HcInjectRef<'_> {
        match &self.inject {
            HcInject::Combined => HcInjectRef::Combined,
            HcInject::Separate(tensor) => HcInjectRef::Separate(tensor),
            HcInject::Absent => HcInjectRef::Absent,
        }
    }

    /// Acrescenta os pesos que o plano Vulkan resolve (`down`, `up`, injeção
    /// separada e a gama da norma) à lista de pré-carga.
    pub(crate) fn push_plan_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        self.push_linear_weights(out);
        out.push(&self.norm_tensor);
    }

    /// Acrescenta as matrizes do mixer (`down`, `up` e injeção separada) à
    /// lista de pesos lineares pré-carregados na carga.
    pub(crate) fn push_linear_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        out.push(&self.down);
        out.push(&self.up);
        if let HcInject::Separate(inject) = &self.inject {
            out.push(inject);
        }
    }

    /// Aloca os buffers do mix para um mixer com estas dimensões.
    ///
    /// Usado pelos testes unitários; o forward do modelo reaproveita um único
    /// workspace para todos os mixers, porque todos têm as mesmas dimensões.
    #[cfg(test)]
    pub(crate) fn scratch(&self) -> Result<HcScratch, ModelError> {
        HcScratch::new(self.n_embd, self.hc, self.low_rank)
    }

    /// Executa o mix das `hc` correntes residuais.
    ///
    /// `residual` tem `hc * n_embd` valores no layout por fluxo; `mixed` recebe
    /// a entrada do bloco `[n_embd]` como média ponderada das correntes
    /// normalizadas com gate `sigmoid(gate)`; `inject_out` recebe os `hc`
    /// pesos de injeção (escalados por `1 / hc`) quando o mixer tem injeção e
    /// precisa ser `None` na cabeça final. Erros: dimensões inválidas, injeção
    /// ausente ou sobrando, workspace de outro mixer ou erro do backend.
    pub(crate) fn mix(
        &self,
        backend: &dyn Backend,
        residual: &[f32],
        mixed: &mut [f32],
        inject_out: Option<&mut [f32]>,
        scratch: &mut HcScratch,
    ) -> Result<(), ModelError> {
        let hc_dim = self.hc * self.n_embd;
        if residual.len() != hc_dim || mixed.len() != self.n_embd {
            return Err(ModelError::InvalidConfig(
                "entrada ou saída HC com dimensão inválida",
            ));
        }
        if !scratch.matches(self) {
            return Err(ModelError::InvalidConfig(
                "workspace HC incompatível com a camada",
            ));
        }
        let inject_out = match (inject_out, self.has_inject()) {
            (Some(buffer), true) if buffer.len() == self.hc => Some(buffer),
            (None, false) => None,
            _ => {
                return Err(ModelError::InvalidConfig(
                    "injeção HC ausente ou com dimensão inválida",
                ));
            }
        };
        {
            let xn = scratch
                .xn
                .as_f32_mut()
                .ok_or(ModelError::InvalidConfig("entrada HC deve ser F32"))?;
            math::grouped_rms_norm(residual, &self.norm, self.n_embd, self.epsilon, xn);
        }
        let inv_hc = 1.0 / self.hc as f32;
        // Calcula o posto baixo (e a injeção) e aplica `silu(lo / hc)`.
        match &self.inject {
            HcInject::Combined => {
                backend.mat_vec(&self.down, &scratch.xn, &mut scratch.lo_down)?;
                let raw = scratch
                    .lo_down
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                let lo = scratch
                    .lo
                    .as_f32_mut()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                for (slot, &value) in lo.iter_mut().zip(&raw[..self.low_rank]) {
                    *slot = math::silu(value * inv_hc);
                }
                if let Some(buffer) = inject_out {
                    let tail = &raw[self.low_rank..self.low_rank + self.hc];
                    for (slot, &value) in buffer.iter_mut().zip(tail) {
                        *slot = value * inv_hc;
                    }
                }
            }
            HcInject::Separate(inject_weight) => {
                backend.mat_vec(&self.down, &scratch.xn, &mut scratch.lo_plain)?;
                backend.mat_vec(inject_weight, &scratch.xn, &mut scratch.inject)?;
                let raw = scratch
                    .lo_plain
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                let lo = scratch
                    .lo
                    .as_f32_mut()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                for (slot, &value) in lo.iter_mut().zip(raw) {
                    *slot = math::silu(value * inv_hc);
                }
                let raw_inject = scratch
                    .inject
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("injeção HC deve ser F32"))?;
                if let Some(buffer) = inject_out {
                    for (slot, &value) in buffer.iter_mut().zip(raw_inject) {
                        *slot = value * inv_hc;
                    }
                }
            }
            HcInject::Absent => {
                backend.mat_vec(&self.down, &scratch.xn, &mut scratch.lo_plain)?;
                let raw = scratch
                    .lo_plain
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                let lo = scratch
                    .lo
                    .as_f32_mut()
                    .ok_or(ModelError::InvalidConfig("posto baixo HC deve ser F32"))?;
                for (slot, &value) in lo.iter_mut().zip(raw) {
                    *slot = math::silu(value * inv_hc);
                }
            }
        }
        backend.mat_vec(&self.up, &scratch.lo, &mut scratch.gate)?;
        let xn = scratch
            .xn
            .as_f32()
            .ok_or(ModelError::InvalidConfig("entrada HC deve ser F32"))?;
        let gate = scratch
            .gate
            .as_f32()
            .ok_or(ModelError::InvalidConfig("gate HC deve ser F32"))?;
        mixed.fill(0.0);
        #[cfg(target_arch = "x86_64")]
        if self.n_embd % 8 == 0 && super::simd::available() {
            // SAFETY: AVX2/FMA detectados, `n_embd` múltiplo de 8 e `xn`/`gate`
            // têm `hc * n_embd` valores (formas validadas na construção).
            unsafe {
                super::simd::sigmoid_mix(xn, gate, self.hc, self.n_embd, inv_hc, mixed);
            }
            return Ok(());
        }
        for (feature, out) in mixed.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for stream in 0..self.hc {
                let index = stream * self.n_embd + feature;
                sum += xn[index] * math::sigmoid(gate[index]);
            }
            *out = sum * inv_hc;
        }
        Ok(())
    }
}

/// Espalha a saída do bloco nas `hc` correntes residuais.
///
/// Cada fluxo recebe `weight = 2 * sigmoid(inject[s])` multiplicando a mesma
/// saída `block` (`[n_embd]`), somada à corrente `s` de `residual`
/// (`[hc * n_embd]`, layout por fluxo). Erros: dimensões incompatíveis.
pub(crate) fn combine(
    residual: &mut [f32],
    block: &[f32],
    inject: &[f32],
    n_embd: usize,
) -> Result<(), ModelError> {
    if n_embd == 0
        || block.len() != n_embd
        || inject.is_empty()
        || residual.len() % n_embd != 0
        || residual.len() / n_embd != inject.len()
    {
        return Err(ModelError::InvalidConfig(
            "combine HC com dimensão inválida",
        ));
    }
    #[cfg(target_arch = "x86_64")]
    if n_embd % 8 == 0 && super::simd::available() {
        // SAFETY: AVX2/FMA detectados, `n_embd` múltiplo de 8 e buffers com
        // `inject.len() * n_embd` e `n_embd` valores (validados acima).
        unsafe {
            super::simd::combine(residual, block, inject, n_embd);
        }
        return Ok(());
    }
    for (stream, &value) in inject.iter().enumerate() {
        let weight = 2.0 * math::sigmoid(value);
        let base = stream * n_embd;
        for (slot, &out) in residual[base..base + n_embd].iter_mut().zip(block) {
            *slot += out * weight;
        }
    }
    Ok(())
}
