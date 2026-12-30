//! Execução de referência do CLIP ViT e do projetor LLaVA.

use std::path::Path;

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufFile;

use crate::{
    VisionError,
    config::Config,
    image_input,
    weights::{Norm, Weights},
};

/// Encoder visual LLaVA 1.5 com projetor MLP carregado de um mmproj GGUF.
pub struct LlavaVision {
    config: Config,
    weights: Weights,
}

impl LlavaVision {
    /// Carrega um mmproj CLIP/MLP com pesos F16 ou F32.
    ///
    /// # Errors
    ///
    /// Retorna erro para metadados, tensores ou formatos incompatíveis.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, VisionError> {
        Self::from_gguf(&GgufFile::open(path)?)
    }

    /// Carrega o encoder de um GGUF já aberto.
    ///
    /// # Errors
    ///
    /// Retorna erro se o arquivo não corresponder ao perfil CLIP/MLP suportado.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, VisionError> {
        let config = Config::read(file)?;
        let weights = Weights::load(file, &config)?;
        Ok(Self { config, weights })
    }

    /// Dimensão dos embeddings produzidos para o modelo de linguagem.
    #[must_use]
    pub fn output_width(&self) -> usize {
        self.weights.output_width
    }

    /// Quantidade de posições de contexto ocupadas por uma imagem.
    #[must_use]
    pub fn image_tokens(&self) -> usize {
        self.config.patches()
    }

    /// Codifica uma imagem RGB intercalada em embeddings `[patches, output_width]`.
    ///
    /// # Errors
    ///
    /// Retorna erro para dimensões RGB inválidas ou falha de execução do backend.
    pub fn encode_rgb(
        &self,
        backend: &dyn Backend,
        width: u32,
        height: u32,
        rgb: &[u8],
    ) -> Result<Tensor, VisionError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3));
        if expected != Some(rgb.len()) || width == 0 || height == 0 {
            return Err(VisionError::Invalid("dimensões RGB inválidas".into()));
        }
        let cfg = &self.config;
        let patches = image_input::patches(cfg, width, height, rgb)?;
        let input = Tensor::from_f32(
            Shape::new(vec![cfg.patches(), 3 * cfg.patch * cfg.patch]),
            patches,
        )?;
        let mut x = Tensor::zeros_f32(Shape::new(vec![cfg.patches() + 1, cfg.width]))?;
        let mut projected = Tensor::zeros_f32(Shape::new(vec![cfg.patches(), cfg.width]))?;
        backend.mat_mul(&self.weights.patch, &input, &mut projected)?;
        let values = x
            .as_f32_mut()
            .ok_or_else(|| VisionError::Invalid("ativação F32".into()))?;
        values[..cfg.width].copy_from_slice(&self.weights.class);
        values[cfg.width..].copy_from_slice(
            projected
                .as_f32()
                .ok_or_else(|| VisionError::Invalid("patches F32".into()))?,
        );
        if let Some(bias) = &self.weights.patch_bias {
            for row in values[cfg.width..].chunks_exact_mut(cfg.width) {
                for (v, b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            }
        }
        let positions = self.weights.position.to_f32();
        for (v, p) in values.iter_mut().zip(positions) {
            *v += p;
        }
        if let Some(norm) = &self.weights.pre {
            x = normalize(&x, norm, cfg.eps)?;
        }
        for layer in &self.weights.layers {
            let normalized = normalize(&x, &layer.norm1, cfg.eps)?;
            let q = layer.q.apply(backend, &normalized)?;
            let k = layer.k.apply(backend, &normalized)?;
            let v = layer.v.apply(backend, &normalized)?;
            let attention = full_attention(&q, &k, &v, cfg.heads)?;
            let attention = layer.out.apply(backend, &attention)?;
            x = add(backend, &x, &attention)?;
            let normalized = normalize(&x, &layer.norm2, cfg.eps)?;
            let mut up = layer.up.apply(backend, &normalized)?;
            if cfg.use_gelu {
                gelu(&mut up)?;
            } else {
                quick_gelu(&mut up)?;
            }
            let down = layer.down.apply(backend, &up)?;
            x = add(backend, &x, &down)?;
        }
        if let Some(norm) = &self.weights.post {
            x = normalize(&x, norm, cfg.eps)?;
        }
        // O token CLS participa do encoder e é removido antes do projetor.
        let patches = x
            .as_f32()
            .ok_or_else(|| VisionError::Invalid("features F32".into()))?[cfg.width..]
            .to_vec();
        let features = Tensor::from_f32(Shape::new(vec![cfg.patches(), cfg.width]), patches)?;
        let mut hidden = self.weights.projector1.apply(backend, &features)?;
        gelu(&mut hidden)?;
        self.weights.projector2.apply(backend, &hidden)
    }

    /// Decodifica JPEG ou PNG local e produz embeddings visuais.
    ///
    /// # Errors
    ///
    /// Retorna erro de leitura, decodificação ou execução.
    pub fn encode_file(
        &self,
        backend: &dyn Backend,
        path: impl AsRef<Path>,
    ) -> Result<Tensor, VisionError> {
        let reader = image::ImageReader::open(path).map_err(image::ImageError::IoError)?;
        let image = reader
            .with_guessed_format()
            .map_err(image::ImageError::IoError)?
            .decode()?
            .to_rgb8();
        self.encode_rgb(backend, image.width(), image.height(), image.as_raw())
    }

    /// Decodifica JPEG ou PNG em memória e produz embeddings visuais.
    ///
    /// # Errors
    ///
    /// Retorna erro de decodificação ou de execução do backend.
    pub fn encode_bytes(&self, backend: &dyn Backend, bytes: &[u8]) -> Result<Tensor, VisionError> {
        let image = image::load_from_memory(bytes)?.to_rgb8();
        self.encode_rgb(backend, image.width(), image.height(), image.as_raw())
    }
}

/// Soma duas ativações de mesmo formato.
fn add(backend: &dyn Backend, a: &Tensor, b: &Tensor) -> Result<Tensor, VisionError> {
    let mut out = Tensor::zeros_f32(a.shape().clone())?;
    backend.add(a, b, &mut out)?;
    Ok(out)
}

/// LayerNorm por linha, com variância populacional e parâmetros CLIP.
fn normalize(input: &Tensor, norm: &Norm, eps: f32) -> Result<Tensor, VisionError> {
    let values = input
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("normalização exige F32".into()))?;
    let width = norm.weight.len();
    let mut result = Vec::with_capacity(values.len());
    for row in values.chunks_exact(width) {
        let mean = row.iter().sum::<f32>() / width as f32;
        let variance = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / width as f32;
        let inv = (variance + eps).sqrt().recip();
        result.extend(
            row.iter()
                .zip(&norm.weight)
                .zip(&norm.bias)
                .map(|((&v, &w), &b)| (v - mean) * inv * w + b),
        );
    }
    Ok(Tensor::from_f32(input.shape().clone(), result)?)
}

/// GELU aproximada por tanh, usada pelo grafo LLaVA de referência.
fn gelu(input: &mut Tensor) -> Result<(), VisionError> {
    let values = input
        .as_f32_mut()
        .ok_or_else(|| VisionError::Invalid("GELU exige F32".into()))?;
    for x in values {
        *x = 0.5 * *x * (1.0 + (0.797_884_6 * (*x + 0.044715 * x.powi(3))).tanh());
    }
    Ok(())
}

/// QuickGELU do CLIP OpenAI.
fn quick_gelu(input: &mut Tensor) -> Result<(), VisionError> {
    let values = input
        .as_f32_mut()
        .ok_or_else(|| VisionError::Invalid("QuickGELU exige F32".into()))?;
    for x in values {
        *x = *x / (1.0 + (-1.702 * *x).exp());
    }
    Ok(())
}

/// Atenção visual bidirecional sobre CLS e patches, em layout [token, canal].
fn full_attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Result<Tensor, VisionError> {
    let dims = q.shape().dims();
    let (tokens, width) = (dims[0], dims[1]);
    let head_dim = width / heads;
    let scale = (head_dim as f32).sqrt().recip();
    let q = q
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("Q deve ser F32".into()))?;
    let k = k
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("K deve ser F32".into()))?;
    let v = v
        .as_f32()
        .ok_or_else(|| VisionError::Invalid("V deve ser F32".into()))?;
    let mut output = vec![0.0; tokens * width];
    let mut scores = vec![0.0f32; tokens];
    for head in 0..heads {
        for query in 0..tokens {
            let q_start = query * width + head * head_dim;
            for (key, score) in scores.iter_mut().enumerate() {
                let k_start = key * width + head * head_dim;
                *score = (0..head_dim)
                    .map(|d| q[q_start + d] * k[k_start + d])
                    .sum::<f32>()
                    * scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for score in &mut scores {
                *score = (*score - max).exp();
            }
            let inv = scores.iter().sum::<f32>().recip();
            for (key, score) in scores.iter().enumerate() {
                let start = key * width + head * head_dim;
                for d in 0..head_dim {
                    output[q_start + d] += score * inv * v[start + d];
                }
            }
        }
    }
    Ok(Tensor::from_f32(Shape::new(vec![tokens, width]), output)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atencao_visual_inclui_tokens_futuros() {
        let shape = Shape::new(vec![2, 2]);
        let q = Tensor::from_f32(shape.clone(), vec![0.0; 4]).expect("Q");
        let k = Tensor::from_f32(shape.clone(), vec![0.0; 4]).expect("K");
        let v = Tensor::from_f32(shape, vec![1.0, 3.0, 5.0, 7.0]).expect("V");
        let out = full_attention(&q, &k, &v, 1).expect("atenção");
        assert_eq!(out.as_f32().expect("F32"), &[3.0, 5.0, 3.0, 5.0]);
    }
}
