//! Encoder visual Gemma 4 com pooling espacial e projeção multimodal.

use std::path::Path;

use lobster_core_backend::Backend;
use lobster_core_cpu::ThreadPool;
use lobster_core_tensor::Tensor;
use lobster_llm_gguf::{ArrayValue, GgufFile};

use crate::VisionError;

mod attention;
mod encode;
mod input;
mod layers;
mod math;
mod parallel;
mod profile;
mod rope;

/// Encoder visual Gemma 4 carregado de um mmproj GGUF.
pub struct Gemma4Vision {
    config: Config,
    weights: layers::Weights,
}

struct Config {
    patch: usize,
    width: usize,
    heads: usize,
    ffn: usize,
    blocks: usize,
    merge: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
    output: usize,
}

impl Config {
    // Lê o perfil visual e valida as dimensões usadas pelo encoder.
    fn read(file: &GgufFile) -> Result<Self, VisionError> {
        let m = file.metadata();
        if m.get_str("clip.vision.projector_type") != Some("gemma4v") {
            return Err(VisionError::Invalid("projetor esperado: gemma4v".into()));
        }
        let size = |key: &str| {
            m.get_u32(key)
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .ok_or_else(|| VisionError::Invalid(format!("metadado inválido: {key}")))
        };
        let array = |key: &str| -> Result<[f32; 3], VisionError> {
            let values = m
                .get(key)
                .and_then(|v| v.as_array())
                .and_then(|a| match a {
                    ArrayValue::F32(v) => Some(v.as_slice()),
                    _ => None,
                })
                .ok_or_else(|| VisionError::Invalid(format!("metadado inválido: {key}")))?;
            values
                .get(..3)
                .and_then(|v| v.try_into().ok())
                .ok_or_else(|| VisionError::Invalid(format!("metadado inválido: {key}")))
        };
        let width = size("clip.vision.embedding_length")?;
        let heads = size("clip.vision.attention.head_count")?;
        let patch = size("clip.vision.patch_size")?;
        let merge = m.get_u32("clip.vision.projector.scale_factor").unwrap_or(3) as usize;
        let eps = match m.get("clip.vision.attention.layer_norm_epsilon") {
            Some(lobster_llm_gguf::MetadataValue::F32(v)) => *v,
            _ => 1e-6,
        };
        let mean = array("clip.vision.image_mean")?;
        let std = array("clip.vision.image_std")?;
        if width % heads != 0
            || (width / heads) % 4 != 0
            || patch > 128
            || merge == 0
            || merge > 8
            || !eps.is_finite()
            || eps <= 0.0
            || mean.iter().any(|v| !v.is_finite())
            || std.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(VisionError::Invalid(
                "dimensões ou escalas visuais inválidas".into(),
            ));
        }
        Ok(Self {
            patch,
            width,
            heads,
            merge,
            eps,
            mean,
            std,
            ffn: size("clip.vision.feed_forward_length")?,
            blocks: size("clip.vision.block_count")?,
            output: size("clip.vision.projection_dim")?,
        })
    }
}

impl Gemma4Vision {
    /// Abre um projetor visual Gemma 4 em disco.
    ///
    /// Retorna erro para metadados ou tensores incompatíveis.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, VisionError> {
        Self::from_gguf(&GgufFile::open(path)?)
    }

    /// Carrega o encoder de um GGUF já aberto.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, VisionError> {
        let config = Config::read(file)?;
        let weights = layers::Weights::load(file, &config)?;
        Ok(Self { config, weights })
    }

    /// Dimensão dos embeddings produzidos pelo projetor.
    #[must_use]
    pub fn output_width(&self) -> usize {
        self.config.output
    }

    /// Calcula as posições ocupadas pela imagem local após redimensionamento.
    pub fn image_tokens(&self, path: impl AsRef<Path>) -> Result<usize, VisionError> {
        let (w, h) = image::ImageReader::open(path)
            .map_err(image::ImageError::IoError)?
            .into_dimensions()?;
        self.tokens_for_size(w, h)
    }

    /// Calcula as posições ocupadas por uma imagem JPEG/PNG em memória.
    pub fn image_tokens_bytes(&self, bytes: &[u8]) -> Result<usize, VisionError> {
        let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(image::ImageError::IoError)?
            .into_dimensions()?;
        self.tokens_for_size(w, h)
    }

    // Converte dimensões originais no número de tokens após o redimensionamento.
    fn tokens_for_size(&self, w: u32, h: u32) -> Result<usize, VisionError> {
        let (w, h) = input::target_size(w, h, self.config.patch * self.config.merge)?;
        Ok(
            (w as usize / self.config.patch) * (h as usize / self.config.patch)
                / (self.config.merge * self.config.merge),
        )
    }

    /// Codifica uma imagem JPEG ou PNG em embeddings para o modelo de linguagem.
    ///
    /// Usa o caminho de referência em 1 thread no host.
    pub fn encode_file(
        &self,
        backend: &dyn Backend,
        path: impl AsRef<Path>,
    ) -> Result<Tensor, VisionError> {
        self.encode_file_with_threads(backend, path, 1)
    }

    /// Codifica uma imagem usando `threads` trabalhadores nas operações do host.
    ///
    /// `threads <= 1` mantém o caminho escalar de referência. A quantidade de
    /// threads não altera o backend escolhido para as projeções matriciais.
    ///
    /// # Errors
    ///
    /// Retorna erro de imagem, de criação do pool de threads, de encoder ou de
    /// dimensões incompatíveis.
    pub fn encode_file_with_threads(
        &self,
        backend: &dyn Backend,
        path: impl AsRef<Path>,
        threads: usize,
    ) -> Result<Tensor, VisionError> {
        let image = image::ImageReader::open(path)
            .map_err(image::ImageError::IoError)?
            .with_guessed_format()
            .map_err(image::ImageError::IoError)?
            .decode()?
            .to_rgb8();
        self.encode_decoded(backend, image, threads)
    }

    /// Codifica uma imagem JPEG ou PNG em memória em embeddings.
    ///
    /// Usa o caminho de referência em 1 thread no host.
    ///
    /// # Errors
    ///
    /// Retorna erro de imagem, de encoder ou de dimensões incompatíveis.
    pub fn encode_bytes(&self, backend: &dyn Backend, bytes: &[u8]) -> Result<Tensor, VisionError> {
        self.encode_bytes_with_threads(backend, bytes, 1)
    }

    /// Codifica uma imagem em memória usando `threads` trabalhadores no host.
    ///
    /// # Errors
    ///
    /// Retorna erro de imagem, pool de threads, encoder ou dimensões inválidas.
    pub fn encode_bytes_with_threads(
        &self,
        backend: &dyn Backend,
        bytes: &[u8],
        threads: usize,
    ) -> Result<Tensor, VisionError> {
        let image = image::load_from_memory(bytes)?.to_rgb8();
        self.encode_decoded(backend, image, threads)
    }

    // Aplica patches e executa o encoder sobre a imagem já decodificada.
    fn encode_decoded(
        &self,
        backend: &dyn Backend,
        image: image::RgbImage,
        threads: usize,
    ) -> Result<Tensor, VisionError> {
        let (patches, grid_w, grid_h) = input::patches(&self.config, &image)?;
        let pool = if threads > 1 {
            Some(ThreadPool::new(threads)?)
        } else {
            None
        };
        self.weights.encode(
            backend,
            &self.config,
            &patches,
            grid_w,
            grid_h,
            pool.as_ref(),
        )
    }
}
