//! Pesos do encoder visual Gemma 4 e projeções com limites de ativação.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufFile;

use crate::{
    VisionError,
    weights::{dense, vector},
};

use super::{Config, math};

struct Linear {
    weight: Tensor,
    bounds: [f32; 4],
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
        Ok(Self { weight, bounds })
    }

    // Aplica limites e produto matricial a linhas contíguas.
    fn apply(&self, backend: &dyn Backend, input: &Tensor) -> Result<Tensor, VisionError> {
        let rows = input.shape().dims()[0];
        let mut clipped = input.clone();
        if self.bounds[0].is_finite() || self.bounds[1].is_finite() {
            let values = clipped
                .as_f32_mut()
                .ok_or_else(|| VisionError::Invalid("ativação visual deve ser F32".into()))?;
            for v in values {
                *v = v.clamp(self.bounds[0], self.bounds[1]);
            }
        }
        let mut out = Tensor::zeros_f32(Shape::new(vec![rows, self.weight.shape().dims()[0]]))?;
        backend.mat_mul(&self.weight, &clipped, &mut out)?;
        if self.bounds[2].is_finite() || self.bounds[3].is_finite() {
            let values = out
                .as_f32_mut()
                .ok_or_else(|| VisionError::Invalid("saída visual deve ser F32".into()))?;
            for v in values {
                *v = v.clamp(self.bounds[2], self.bounds[3]);
            }
        }
        Ok(out)
    }
}

struct Layer {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    attn_post: Vec<f32>,
    ffn_post: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

pub(super) struct Weights {
    patch: Tensor,
    position: Tensor,
    layers: Vec<Layer>,
    projection: Linear,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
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

    // Executa o ViT bidimensional e reduz cada região espacial a um token.
    pub(super) fn encode(
        &self,
        backend: &dyn Backend,
        c: &Config,
        patches: &[f32],
        gx: usize,
        gy: usize,
    ) -> Result<Tensor, VisionError> {
        let count = gx * gy;
        let patch_dim = 3 * c.patch * c.patch;
        let input = Tensor::from_f32(Shape::new(vec![count, patch_dim]), patches.to_vec())?;
        let mut x = Tensor::zeros_f32(Shape::new(vec![count, c.width]))?;
        backend.mat_mul(&self.patch, &input, &mut x)?;
        let pos = self
            .position
            .as_f32()
            .ok_or_else(|| VisionError::Invalid("posições devem ser F32".into()))?;
        let n_pos = self.position.shape().dims()[1];
        if gx > n_pos || gy > n_pos {
            return Err(VisionError::Invalid("grade excede posições visuais".into()));
        }
        let values = x
            .as_f32_mut()
            .ok_or_else(|| VisionError::Invalid("ativação visual deve ser F32".into()))?;
        for (i, row) in values.chunks_exact_mut(c.width).enumerate() {
            let px = (i % gx) * c.width;
            let py = (n_pos + i / gx) * c.width;
            for j in 0..c.width {
                row[j] += pos[px + j] + pos[py + j];
            }
        }
        for layer in &self.layers {
            let norm = math::normalize(&x, &layer.norm1, c.eps)?;
            let mut q = layer.q.apply(backend, &norm)?;
            let mut k = layer.k.apply(backend, &norm)?;
            let mut v = layer.v.apply(backend, &norm)?;
            math::prepare_qkv(&mut q, Some(&layer.q_norm), c, gx)?;
            math::prepare_qkv(&mut k, Some(&layer.k_norm), c, gx)?;
            math::prepare_qkv(&mut v, None, c, gx)?;
            let attn = math::attention(&q, &k, &v, c.heads)?;
            let out = layer.out.apply(backend, &attn)?;
            let out = math::normalize(&out, &layer.attn_post, c.eps)?;
            x = math::add(&x, &out)?;
            let norm = math::normalize(&x, &layer.norm2, c.eps)?;
            let gate = layer.gate.apply(backend, &norm)?;
            let up = layer.up.apply(backend, &norm)?;
            let activated = math::gated_gelu(&gate, &up)?;
            let down = layer.down.apply(backend, &activated)?;
            let down = math::normalize(&down, &layer.ffn_post, c.eps)?;
            x = math::add(&x, &down)?;
        }
        let pooled = math::pool(&x, gx, gy, c)?;
        let mut pooled = math::normalize(&pooled, &vec![1.0; c.width], c.eps)?;
        if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
            let data = pooled
                .as_f32_mut()
                .ok_or_else(|| VisionError::Invalid("pooling deve ser F32".into()))?;
            for row in data.chunks_exact_mut(c.width) {
                for ((v, b), s) in row.iter_mut().zip(bias).zip(scale) {
                    *v = (*v - b) * s;
                }
            }
        }
        let data = pooled
            .as_f32_mut()
            .ok_or_else(|| VisionError::Invalid("pooling deve ser F32".into()))?;
        for row in data.chunks_exact_mut(c.width) {
            math::rms(row, None, c.eps);
        }
        self.projection.apply(backend, &pooled)
    }
}
