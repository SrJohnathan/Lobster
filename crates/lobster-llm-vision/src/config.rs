//! Metadados do CLIP e limites do caminho LLaVA MLP.

use lobster_llm_gguf::{ArrayValue, GgufFile, MetadataValue};

use crate::VisionError;

/// Dimensões validadas do encoder visual.
pub(crate) struct Config {
    pub size: usize,
    pub patch: usize,
    pub width: usize,
    pub heads: usize,
    pub ff: usize,
    pub feature: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub use_gelu: bool,
}

impl Config {
    /// Lê o perfil CLIP com projetor MLP de um mmproj.
    pub(crate) fn read(file: &GgufFile) -> Result<Self, VisionError> {
        let meta = file.metadata();
        if meta.get_str("general.architecture") != Some("clip")
            || meta.get_bool("clip.has_vision_encoder") == Some(false)
        {
            return Err(VisionError::Invalid(
                "mmproj deve conter um encoder CLIP visual".into(),
            ));
        }
        if meta
            .get_str("clip.vision.mm_patch_merge_type")
            .is_some_and(|v| v != "flat")
            || meta.get("clip.vision.image_grid_pinpoints").is_some()
        {
            return Err(VisionError::Invalid(
                "somente patches flat são suportados".into(),
            ));
        }
        if meta.get_bool("clip.use_silu") == Some(true) {
            return Err(VisionError::Invalid(
                "ativação SiLU não suportada no CLIP".into(),
            ));
        }
        let projector = meta
            .get_str("clip.projector_type")
            .or_else(|| meta.get_str("clip.vision.projector_type"));
        if projector != Some("mlp") {
            return Err(VisionError::Invalid("projetor deve ser mlp".into()));
        }
        let number = |key: &str| -> Result<usize, VisionError> {
            meta.get_u32(key)
                .map(|n| n as usize)
                .filter(|&n| n > 0)
                .ok_or_else(|| VisionError::Invalid(format!("metadado inválido: {key}")))
        };
        let size = number("clip.vision.image_size")?;
        let patch = number("clip.vision.patch_size")?;
        let width = number("clip.vision.embedding_length")?;
        let heads = number("clip.vision.attention.head_count")?;
        let ff = number("clip.vision.feed_forward_length")?;
        let layers = number("clip.vision.block_count")?;
        if size > 1024
            || patch > size
            || size % patch != 0
            || (size / patch).pow(2) > 4096
            || width > 8192
            || ff > 32768
            || heads > width
            || width % heads != 0
            || layers > 128
        {
            return Err(VisionError::Invalid("dimensões CLIP incompatíveis".into()));
        }
        let eps = match meta.get("clip.vision.attention.layer_norm_epsilon") {
            Some(MetadataValue::F32(value)) if value.is_finite() && *value > 0.0 => *value,
            _ => return Err(VisionError::Invalid("epsilon CLIP inválido".into())),
        };
        let feature = match meta.get("clip.vision.feature_layer") {
            None => layers.saturating_sub(1),
            Some(MetadataValue::Array(ArrayValue::I32(values)))
                if values.len() == 1 && values[0] >= 0 && values[0] as usize <= layers =>
            {
                values[0] as usize
            }
            _ => {
                return Err(VisionError::Invalid(
                    "seleção de camada CLIP não suportada".into(),
                ));
            }
        };
        let channel = |key: &str, default: [f32; 3]| -> Result<[f32; 3], VisionError> {
            match meta.get(key) {
                None => Ok(default),
                Some(MetadataValue::Array(ArrayValue::F32(v)))
                    if v.len() == 3 && v.iter().all(|x| x.is_finite()) =>
                {
                    Ok([v[0], v[1], v[2]])
                }
                _ => Err(VisionError::Invalid(format!("canal inválido: {key}"))),
            }
        };
        let mean = channel(
            "clip.vision.image_mean",
            [0.48145466, 0.4578275, 0.40821073],
        )?;
        let std = channel("clip.vision.image_std", [0.26862954, 0.2613026, 0.2757771])?;
        if std.iter().any(|&v| v <= 0.0) {
            return Err(VisionError::Invalid("desvio padrão CLIP inválido".into()));
        }
        Ok(Self {
            size,
            patch,
            width,
            heads,
            ff,
            feature,
            eps,
            mean,
            std,
            use_gelu: meta.get_bool("clip.use_gelu").unwrap_or(false),
        })
    }

    pub(crate) fn patches(&self) -> usize {
        (self.size / self.patch).pow(2)
    }
}
