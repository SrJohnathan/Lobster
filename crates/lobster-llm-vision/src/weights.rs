//! Pesos densos do CLIP e do projetor LLaVA.

use lobster_core_backend::Backend;
use lobster_core_tensor::{F16, Shape, Tensor};
use lobster_llm_gguf::{GgmlType, GgufFile};

use crate::{VisionError, config::Config};

/// Lê um tensor denso preservando F16 nos pesos matriciais.
pub(crate) fn dense(
    file: &GgufFile,
    name: &str,
    expected: &[usize],
    shape: Vec<usize>,
) -> Result<Tensor, VisionError> {
    let info = file
        .tensor(name)
        .ok_or_else(|| VisionError::Invalid(format!("tensor ausente: {name}")))?;
    let dims: Vec<_> = info
        .dims()
        .iter()
        .rev()
        .map(|&n| usize::try_from(n))
        .collect::<Result<_, _>>()
        .map_err(|_| VisionError::Invalid(format!("dimensão inválida: {name}")))?;
    if dims != expected {
        return Err(VisionError::Invalid(format!(
            "{name}: forma {dims:?}, esperada {expected:?}"
        )));
    }
    let bytes = file.tensor_data(info)?;
    let shape = Shape::new(shape);
    match info.ggml_type() {
        GgmlType::F32 => {
            let values = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Ok(Tensor::from_f32(shape, values)?)
        }
        GgmlType::F16 => {
            let values = bytes
                .chunks_exact(2)
                .map(|b| F16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                .collect();
            Ok(Tensor::from_f16(shape, values)?)
        }
        other => Err(VisionError::Invalid(format!(
            "{name}: tipo {other:?} não suportado no mmproj"
        ))),
    }
}

/// Carrega um vetor de parâmetros em F32.
pub(crate) fn vector(file: &GgufFile, name: &str, width: usize) -> Result<Vec<f32>, VisionError> {
    Ok(dense(file, name, &[width], vec![width])?.to_f32())
}

/// Lê um vetor opcional com forma conhecida.
fn optional_vector(
    file: &GgufFile,
    name: &str,
    width: usize,
) -> Result<Option<Vec<f32>>, VisionError> {
    if file.tensor(name).is_some() {
        Ok(Some(vector(file, name, width)?))
    } else {
        Ok(None)
    }
}

pub(crate) struct Linear {
    weight: Tensor,
    bias: Option<Vec<f32>>,
}

impl Linear {
    /// Carrega uma projeção de `input` para `output`.
    pub(crate) fn load(
        file: &GgufFile,
        prefix: &str,
        input: usize,
        output: usize,
    ) -> Result<Self, VisionError> {
        let weight = dense(
            file,
            &format!("{prefix}.weight"),
            &[output, input],
            vec![output, input],
        )?;
        let bias = optional_vector(file, &format!("{prefix}.bias"), output)?;
        Ok(Self { weight, bias })
    }

    /// Aplica a projeção a linhas contíguas e soma o viés.
    pub(crate) fn apply(
        &self,
        backend: &dyn Backend,
        input: &Tensor,
    ) -> Result<Tensor, VisionError> {
        let rows = input.shape().dims()[0];
        let width = self.weight.shape().dims()[0];
        let mut output = Tensor::zeros_f32(Shape::new(vec![rows, width]))?;
        backend.mat_mul_transient(&self.weight, input, &mut output)?;
        if let Some(bias) = &self.bias {
            let values = output
                .as_f32_mut()
                .ok_or_else(|| VisionError::Invalid("saída deve ser F32".into()))?;
            for row in values.chunks_exact_mut(width) {
                for (value, b) in row.iter_mut().zip(bias) {
                    *value += b;
                }
            }
        }
        Ok(output)
    }
}

pub(crate) struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Norm {
    /// Carrega os parâmetros da normalização por média e variância.
    pub(crate) fn load(file: &GgufFile, prefix: &str, width: usize) -> Result<Self, VisionError> {
        Ok(Self {
            weight: vector(file, &format!("{prefix}.weight"), width)?,
            bias: vector(file, &format!("{prefix}.bias"), width)?,
        })
    }
}

pub(crate) struct Layer {
    pub norm1: Norm,
    pub norm2: Norm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    pub up: Linear,
    pub down: Linear,
}

impl Layer {
    /// Carrega um bloco transformer visual CLIP.
    pub(crate) fn load(file: &GgufFile, cfg: &Config, index: usize) -> Result<Self, VisionError> {
        let name = |suffix: &str| format!("v.blk.{index}.{suffix}");
        // Conversores antigos de CLIP inverteram os nomes ffn_up e ffn_down.
        let swapped = cfg.ff != cfg.width
            && file
                .tensor(&format!("{}.weight", name("ffn_down")))
                .is_some_and(|info| info.dims().first() == Some(&(cfg.width as u64)));
        let (up, down) = if swapped {
            ("ffn_down", "ffn_up")
        } else {
            ("ffn_up", "ffn_down")
        };
        Ok(Self {
            norm1: Norm::load(file, &name("ln1"), cfg.width)?,
            norm2: Norm::load(file, &name("ln2"), cfg.width)?,
            q: Linear::load(file, &name("attn_q"), cfg.width, cfg.width)?,
            k: Linear::load(file, &name("attn_k"), cfg.width, cfg.width)?,
            v: Linear::load(file, &name("attn_v"), cfg.width, cfg.width)?,
            out: Linear::load(file, &name("attn_out"), cfg.width, cfg.width)?,
            up: Linear::load(file, &name(up), cfg.width, cfg.ff)?,
            down: Linear::load(file, &name(down), cfg.ff, cfg.width)?,
        })
    }
}

pub(crate) struct Weights {
    pub patch: Tensor,
    pub patch_bias: Option<Vec<f32>>,
    pub class: Vec<f32>,
    pub position: Tensor,
    pub pre: Option<Norm>,
    pub post: Option<Norm>,
    pub layers: Vec<Layer>,
    pub projector1: Linear,
    pub projector2: Linear,
    pub output_width: usize,
}

impl Weights {
    /// Carrega os pesos usados pela camada de features selecionada.
    pub(crate) fn load(file: &GgufFile, cfg: &Config) -> Result<Self, VisionError> {
        let patch_dim = 3 * cfg.patch * cfg.patch;
        let patch = dense(
            file,
            "v.patch_embd.weight",
            &[cfg.width, 3, cfg.patch, cfg.patch],
            vec![cfg.width, patch_dim],
        )?;
        let patch_bias = optional_vector(file, "v.patch_embd.bias", cfg.width)?;
        let class = vector(file, "v.class_embd", cfg.width)?;
        let position = dense(
            file,
            "v.position_embd.weight",
            &[cfg.patches() + 1, cfg.width],
            vec![cfg.patches() + 1, cfg.width],
        )?;
        let pre = if file.tensor("v.pre_ln.weight").is_some() {
            Some(Norm::load(file, "v.pre_ln", cfg.width)?)
        } else {
            None
        };
        let post = if file.tensor("v.post_ln.weight").is_some() {
            Some(Norm::load(file, "v.post_ln", cfg.width)?)
        } else {
            None
        };
        let layers = (0..cfg.feature)
            .map(|i| Layer::load(file, cfg, i))
            .collect::<Result<_, _>>()?;
        let projector = file
            .tensor("mm.0.weight")
            .ok_or_else(|| VisionError::Invalid("mm.0.weight ausente".into()))?;
        let dims = projector.dims();
        if dims.len() != 2 || dims[0] != cfg.width as u64 || dims[1] == 0 || dims[1] > 32768 {
            return Err(VisionError::Invalid(
                "forma do projetor MLP inválida".into(),
            ));
        }
        let hidden = dims[1] as usize;
        let second = file
            .tensor("mm.2.weight")
            .ok_or_else(|| VisionError::Invalid("mm.2.weight ausente".into()))?;
        let second_dims = second.dims();
        if second_dims.len() != 2
            || second_dims[0] != hidden as u64
            || second_dims[1] == 0
            || second_dims[1] > 32768
        {
            return Err(VisionError::Invalid(
                "saída do projetor MLP inválida".into(),
            ));
        }
        let output_width = second_dims[1] as usize;
        let projector1 = Linear::load(file, "mm.0", cfg.width, hidden)?;
        let projector2 = Linear::load(file, "mm.2", hidden, output_width)?;
        Ok(Self {
            patch,
            patch_bias,
            class,
            position,
            pre,
            post,
            layers,
            projector1,
            projector2,
            output_width,
        })
    }
}
