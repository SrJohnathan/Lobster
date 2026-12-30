//! Execução do ViT Gemma 4 com buffers reaproveitados e matemática paralela.
//!
//! O encode usa `Linear::project` (sem clonar ativações) e grava as operações
//! do host nos buffers do chamador. Cada etapa pode ser medida com
//! `LOBSTER_VISION_PROFILE=1`.

use lobster_core_backend::Backend;
use lobster_core_cpu::ThreadPool;
use lobster_core_tensor::{Shape, Tensor};

use crate::VisionError;

use super::{
    Config, attention,
    layers::{Weights, add_position, f32_mut, f32_slice},
    math,
    profile::{Profile, Stage},
    rope::RopeTable,
};

impl Weights {
    // Executa o ViT bidimensional e reduz cada região espacial a um token.
    pub(super) fn encode(
        &self,
        backend: &dyn Backend,
        c: &Config,
        patches: &[f32],
        gx: usize,
        gy: usize,
        pool: Option<&ThreadPool>,
    ) -> Result<Tensor, VisionError> {
        let count = gx * gy;
        let patch_dim = 3 * c.patch * c.patch;
        let width = c.width;
        let ffn = c.ffn;
        let mut profile = Profile::new(backend);
        profile.start(Stage::Patch);
        let input = Tensor::from_f32(Shape::new(vec![count, patch_dim]), patches.to_vec())?;
        let mut x = Tensor::zeros_f32(Shape::new(vec![count, width]))?;
        backend.mat_mul(&self.patch, &input, &mut x)?;
        profile.stop();
        add_position(&mut x, &self.position, c, gx, gy)?;

        // Buffers reaproveitados por todas as camadas; um par de scratch por
        // largura cobre os limites de entrada sem clonar ativações.
        let shape_w = Shape::new(vec![count, width]);
        let shape_f = Shape::new(vec![count, ffn]);
        let mut norm = Tensor::zeros_f32(shape_w.clone())?;
        let mut scratch_w = Tensor::zeros_f32(shape_w.clone())?;
        let mut q = Tensor::zeros_f32(shape_w.clone())?;
        let mut k = Tensor::zeros_f32(shape_w.clone())?;
        let mut v = Tensor::zeros_f32(shape_w.clone())?;
        let mut attn = Tensor::zeros_f32(shape_w.clone())?;
        let mut out = Tensor::zeros_f32(shape_w)?;
        let mut gate = Tensor::zeros_f32(shape_f.clone())?;
        let mut up = Tensor::zeros_f32(shape_f)?;
        let rope = RopeTable::new(c, gx, gy);

        for layer in &self.layers {
            profile.start(Stage::Norm);
            math::normalize_into(
                f32_slice(&x)?,
                &layer.norm1,
                c.eps,
                f32_mut(&mut norm)?,
                pool,
            )?;
            profile.stop();
            profile.start(Stage::QkvProj);
            layer.q.project(backend, &norm, &mut scratch_w, &mut q)?;
            layer.k.project(backend, &norm, &mut scratch_w, &mut k)?;
            layer.v.project(backend, &norm, &mut scratch_w, &mut v)?;
            profile.stop();
            profile.start(Stage::QkvPrep);
            math::prepare_qkv(f32_mut(&mut q)?, Some(&layer.q_norm), c, &rope, pool)?;
            math::prepare_qkv(f32_mut(&mut k)?, Some(&layer.k_norm), c, &rope, pool)?;
            math::prepare_qkv(f32_mut(&mut v)?, None, c, &rope, pool)?;
            profile.stop();
            profile.start(Stage::Attention);
            attention::attention(
                f32_slice(&q)?,
                f32_slice(&k)?,
                f32_slice(&v)?,
                count,
                width,
                c.heads,
                f32_mut(&mut attn)?,
                pool,
            )?;
            profile.stop();
            profile.start(Stage::AttnOut);
            layer
                .out
                .project(backend, &attn, &mut scratch_w, &mut out)?;
            math::normalize_into(
                f32_slice(&out)?,
                &layer.attn_post,
                c.eps,
                f32_mut(&mut norm)?,
                pool,
            )?;
            math::add_in_place(f32_mut(&mut x)?, f32_slice(&norm)?, width, pool)?;
            profile.stop();
            profile.start(Stage::Norm);
            math::normalize_into(
                f32_slice(&x)?,
                &layer.norm2,
                c.eps,
                f32_mut(&mut norm)?,
                pool,
            )?;
            profile.stop();
            profile.start(Stage::FfnProj);
            layer
                .gate
                .project(backend, &norm, &mut scratch_w, &mut gate)?;
            layer.up.project(backend, &norm, &mut scratch_w, &mut up)?;
            profile.stop();
            profile.start(Stage::FfnMath);
            math::gated_gelu_in_place(f32_mut(&mut gate)?, f32_slice(&up)?, ffn, pool)?;
            profile.stop();
            profile.start(Stage::FfnProj);
            // `up` não é mais usado nesta camada; serve de scratch para `down`.
            layer.down.project(backend, &gate, &mut up, &mut out)?;
            profile.stop();
            profile.start(Stage::Norm);
            math::normalize_into(
                f32_slice(&out)?,
                &layer.ffn_post,
                c.eps,
                f32_mut(&mut norm)?,
                pool,
            )?;
            profile.stop();
            profile.start(Stage::FfnMath);
            math::add_in_place(f32_mut(&mut x)?, f32_slice(&norm)?, width, pool)?;
            profile.stop();
        }
        profile.start(Stage::Pool);
        let merged = gx / c.merge * (gy / c.merge);
        let mut pooled_data = vec![0.0_f32; merged * width];
        math::pool(f32_slice(&x)?, gx, gy, c, &mut pooled_data, pool)?;
        let ones = vec![1.0_f32; width];
        let mut pooled_norm = vec![0.0_f32; merged * width];
        math::normalize_into(&pooled_data, &ones, c.eps, &mut pooled_norm, pool)?;
        let mut pooled = Tensor::from_f32(Shape::new(vec![merged, width]), pooled_norm)?;
        if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
            let data = f32_mut(&mut pooled)?;
            for row in data.chunks_exact_mut(width) {
                for ((value, b), s) in row.iter_mut().zip(bias).zip(scale) {
                    *value = (*value - b) * s;
                }
            }
        }
        math::rms_in_place(f32_mut(&mut pooled)?, width, c.eps, pool)?;
        profile.stop();
        profile.start(Stage::Projection);
        let result = self.projection.apply(backend, &pooled)?;
        profile.stop();
        profile.report(merged, count, backend);
        Ok(result)
    }
}
