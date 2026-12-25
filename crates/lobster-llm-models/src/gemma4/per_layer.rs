//! Consulta de embeddings por camada sem expandir a tabela inteira.

use lobster_core_backend::Backend;
use lobster_core_quant::q5_k;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::{GgmlType, GgufFile, SharedSource};

use super::profile;
use crate::{ModelError, weights::load_tensor};

pub(super) enum TokenTable {
    Tensor(Tensor),
    Q5 {
        source: SharedSource,
        offset: usize,
        row_bytes: usize,
        width: usize,
        vocab: usize,
    },
}

impl TokenTable {
    // Q5_K é mantido no mmap, pois a tabela PLE pode ocupar vários GiB em F32.
    pub(super) fn load(gguf: &GgufFile, vocab: usize, width: usize) -> Result<Self, ModelError> {
        let name = "per_layer_token_embd.weight";
        let info = gguf
            .tensor(name)
            .ok_or_else(|| ModelError::MissingTensor(name.into()))?;
        if info.ggml_type() != GgmlType::Q5_K {
            return Ok(Self::Tensor(load_tensor(gguf, name, &[vocab, width])?));
        }
        if info.dims() != [width as u64, vocab as u64] || width % q5_k::BLOCK_VALUES != 0 {
            return Err(ModelError::InvalidConfig(
                "forma da tabela PLE Q5_K inválida",
            ));
        }
        let row_bytes = (width / q5_k::BLOCK_VALUES)
            .checked_mul(q5_k::BLOCK_BYTES)
            .ok_or(ModelError::InvalidConfig("linha PLE excede usize"))?;
        let expected = row_bytes
            .checked_mul(vocab)
            .ok_or(ModelError::InvalidConfig("tabela PLE excede usize"))?;
        let (source, offset, actual) = gguf.tensor_shared(info)?;
        if expected != actual {
            return Err(ModelError::TensorDataLength {
                name: name.into(),
                expected,
                actual,
            });
        }
        Ok(Self::Q5 {
            source,
            offset,
            row_bytes,
            width,
            vocab,
        })
    }

    // Decodifica somente a linha do token solicitado.
    pub(super) fn row(&self, backend: &dyn Backend, token: usize) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Tensor(table) => {
                let mut out = Tensor::zeros_f32(Shape::new(vec![table.shape().dims()[1]]))?;
                backend.embedding(table, token, &mut out)?;
                Ok(out.to_f32())
            }
            Self::Q5 {
                source,
                offset,
                row_bytes,
                width,
                vocab,
            } => {
                if token >= *vocab {
                    return Err(ModelError::InvalidConfig("token PLE fora do vocabulário"));
                }
                // A faixa inteira foi validada na carga e token < vocab.
                let start = offset + token * row_bytes;
                let data = source
                    .as_ref()
                    .as_ref()
                    .get(start..start + row_bytes)
                    .ok_or(ModelError::InvalidConfig("faixa PLE inválida"))?;
                profile::ple_q5(|| {
                    let mut out = vec![0.0; *width];
                    for (block, values) in data
                        .chunks_exact(q5_k::BLOCK_BYTES)
                        .zip(out.chunks_exact_mut(q5_k::BLOCK_VALUES))
                    {
                        let block: &[u8; q5_k::BLOCK_BYTES] = block
                            .try_into()
                            .map_err(|_| ModelError::InvalidConfig("bloco PLE inválido"))?;
                        let values: &mut [f32; q5_k::BLOCK_VALUES] = values
                            .try_into()
                            .map_err(|_| ModelError::InvalidConfig("bloco PLE inválido"))?;
                        q5_k::dequantize_block(block, values);
                    }
                    Ok(out)
                })
            }
        }
    }
}
