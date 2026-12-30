//! Pesos do encoder visual Gemma 4 e projeções com limites de ativação.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufFile;

use crate::{
    VisionError,
    weights::{dense, vector},
};

use super::Config;

pub(super) struct Linear {
    pub(super) weight: Tensor,
    bounds: [f32; 4],
    clamp_input: bool,
    clamp_output: bool,
}

impl Linear {
    // Os limites são opcionais no GGUF e se aplicam antes/depois da projeção.
    fn load(file: &GgufFile, name: &str, input: usize, output: usize) -> Result<Self, VisionError> {
        let weight = dense(
            file,
            &format!("{name}.weight"),
            &[output, input],
            vec![output, input],
        )?;
        let mut bounds = [
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
        ];
        for (i, suffix) in ["input_min", "input_max", "output_min", "output_max"]
            .iter()
            .enumerate()
        {
            let key = format!("{name}.{suffix}");
            if file.tensor(&key).is_some() {
                bounds[i] = vector(file, &key, 1)?[0];
            }
        }
        if bounds.iter().any(|v| v.is_nan()) || bounds[0] > bounds[1] || bounds[2] > bounds[3] {
            return Err(VisionError::Invalid(format!("limites inválidos: {name}")));
        }
        Ok(Self {
            weight,
            bounds,
            clamp_input: bounds[0].is_finite() || bounds[1].is_finite(),
            clamp_output: bounds[2].is_finite() || bounds[3].is_finite(),
        })
    }

    // Copia a entrada para `scratch`, aplica os limites de entrada e executa o
    // produto matricial em `output`; sem limites, usa a própria entrada.
    pub(super) fn project(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
        scratch: &mut Tensor,
        output: &mut Tensor,
    ) -> Result<(), VisionError> {
        let source = if self.clamp_input {
            if scratch.shape().dims() != input.shape().dims() {
                return Err(VisionError::Invalid(
                    "buffer de entrada visual com forma incompatível".into(),
                ));
            }
            let src = f32_slice(input)?;
            let dst = f32_mut(scratch)?;
            dst.copy_from_slice(src);
            clamp_values(dst, self.bounds[0], self.bounds[1]);
            &*scratch
        } else {
            input
        };
        backend.mat_mul_transient(&self.weight, source, output)?;
        if self.clamp_output {
            clamp_values(f32_mut(output)?, self.bounds[2], self.bounds[3]);
        }
        Ok(())
    }

    // Aplica limites e produto matricial alocando uma saída nova (projeção).
    pub(super) fn apply(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
    ) -> Result<Tensor, VisionError> {
        let rows = input.shape().dims()[0];
        let mut clipped = input.clone();
        if self.clamp_input {
            clamp_values(f32_mut(&mut clipped)?, self.bounds[0], self.bounds[1]);
        }
        let mut out = Tensor::zeros_f32(Shape::new(vec![rows, self.weight.shape().dims()[0]]))?;
        backend.mat_mul_transient(&self.weight, &clipped, &mut out)?;
        if self.clamp_output {
            clamp_values(f32_mut(&mut out)?, self.bounds[2], self.bounds[3]);
        }
        Ok(out)
    }
}

pub(super) struct Layer {
    pub(super) norm1: Vec<f32>,
    pub(super) norm2: Vec<f32>,
    pub(super) attn_post: Vec<f32>,
    pub(super) ffn_post: Vec<f32>,
    pub(super) q_norm: Vec<f32>,
    pub(super) k_norm: Vec<f32>,
    pub(super) q: Linear,
    pub(super) k: Linear,
    pub(super) v: Linear,
    pub(super) out: Linear,
    pub(super) gate: Linear,
    pub(super) up: Linear,
    pub(super) down: Linear,
}

pub(super) struct Weights {
    pub(super) patch: Tensor,
    pub(super) position: Tensor,
    pub(super) layers: Vec<Layer>,
    pub(super) projection: Linear,
    pub(super) std_bias: Option<Vec<f32>>,
    pub(super) std_scale: Option<Vec<f32>>,
}

impl Weights {
    // Carrega apenas os tensores do encoder visual e do projetor.
    pub(super) fn load(file: &GgufFile, c: &Config) -> Result<Self, VisionError> {
        let patch_dim = 3 * c.patch * c.patch;
        let patch = dense(
            file,
            "v.patch_embd.weight",
            &[c.width, 3, c.patch, c.patch],
            vec![c.width, patch_dim],
        )?;
        let pos = file
            .tensor("v.position_embd.weight")
            .ok_or_else(|| VisionError::Invalid("posição visual ausente".into()))?;
        if pos.dims().len() != 3
            || pos.dims()[0] != c.width as u64
            || pos.dims()[2] != 2
            || pos.dims()[1] == 0
        {
            return Err(VisionError::Invalid(
                "tabela de posições visuais inválida".into(),
            ));
        }
        let n_pos = pos.dims()[1] as usize;
        let position = dense(
            file,
            "v.position_embd.weight",
            &[2, n_pos, c.width],
            vec![2, n_pos, c.width],
        )?;
        let mut layers = Vec::with_capacity(c.blocks);
        for i in 0..c.blocks {
            let name = |suffix: &str| format!("v.blk.{i}.{suffix}");
            let norm =
                |suffix: &str, width| vector(file, &format!("{}.weight", name(suffix)), width);
            let linear =
                |suffix: &str, input, output| Linear::load(file, &name(suffix), input, output);
            layers.push(Layer {
                norm1: norm("ln1", c.width)?,
                norm2: norm("ln2", c.width)?,
                attn_post: norm("attn_post_norm", c.width)?,
                ffn_post: norm("ffn_post_norm", c.width)?,
                q_norm: norm("attn_q_norm", c.width / c.heads)?,
                k_norm: norm("attn_k_norm", c.width / c.heads)?,
                q: linear("attn_q", c.width, c.width)?,
                k: linear("attn_k", c.width, c.width)?,
                v: linear("attn_v", c.width, c.width)?,
                out: linear("attn_out", c.width, c.width)?,
                gate: linear("ffn_gate", c.width, c.ffn)?,
                up: linear("ffn_up", c.width, c.ffn)?,
                down: linear("ffn_down", c.ffn, c.width)?,
            });
        }
        let optional = |name| -> Result<Option<Vec<f32>>, VisionError> {
            if file.tensor(name).is_some() {
                Ok(Some(vector(file, name, c.width)?))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            patch,
            position,
            layers,
            projection: Linear::load(file, "mm.input_projection", c.width, c.output)?,
            std_bias: optional("v.std_bias")?,
            std_scale: optional("v.std_scale")?,
        })
    }
}

// Soma os embeddings de posição X e Y a cada patch.
pub(super) fn add_position(
    x: &mut Tensor,
    position: &Tensor,
    c: &Config,
    gx: usize,
    gy: usize,
) -> Result<(), VisionError> {
    let pos = position
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("posições devem ser F32".into()))?;
    let n_pos = position.shape().dims()[1];
    if gx > n_pos || gy > n_pos {
        return Err(VisionError::Invalid("grade excede posições visuais".into()));
    }
    let values = f32_mut(x)?;
    for (i, row) in values.chunks_exact_mut(c.width).enumerate() {
        let px = (i % gx) * c.width;
        let py = (n_pos + i / gx) * c.width;
        for j in 0..c.width {
            row[j] += pos[px + j] + pos[py + j];
        }
    }
    Ok(())
}

// Fatia F32 imutável de um tensor de ativação.
pub(super) fn f32_slice(tensor: &Tensor) -> Result<&[f32], VisionError> {
    tensor
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("ativação visual deve ser F32".into()))
}

// Fatia F32 mutável de um tensor de ativação.
pub(super) fn f32_mut(tensor: &mut Tensor) -> Result<&mut [f32], VisionError> {
    tensor
        .as_f32_mut()
        .ok_or_else(|| VisionError::Invalid("ativação visual deve ser F32".into()))
}

// Limita os valores ao intervalo fechado, mantendo o tensor se infinito.
pub(super) fn clamp_values(values: &mut [f32], lo: f32, hi: f32) {
    for v in values {
        *v = v.clamp(lo, hi);
    }
}
