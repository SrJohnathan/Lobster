//! Pilha de especialistas quantizados e pesos do especialista compartilhado.

use std::sync::Arc;

use lobster_core_tensor::{DType, Shape, SharedBytes, Tensor};
use lobster_llm_gguf::GgufSet;

use crate::error::ModelError;

/// Pilha de `n_expert` matrizes quantizadas de mesma forma, sem cópia.
///
/// Cada especialista compartilha a fonte (mmap) e ocupa uma faixa contígua;
/// a fatia de cada um é criada na carga como um [`Tensor`] próprio, para que
/// caches do backend (repack por identidade de conteúdo) tenham chave estável.
pub struct ExpertStack {
    dtype: DType,
    shape: [usize; 2],
    experts: Vec<Tensor>,
}

impl ExpertStack {
    /// Cria a pilha a partir de bytes quantizados já disponíveis em memória.
    ///
    /// `shape` é a forma `[linhas, colunas]` de um especialista; `len` precisa
    /// ser exatamente `n_expert * linhas * colunas` convertido para os blocos
    /// de `dtype`. Erros: tipo não quantizado, forma inválida, contagem de
    /// especialistas zero ou faixa fora da fonte.
    pub fn from_shared(
        dtype: DType,
        shape: [usize; 2],
        n_expert: usize,
        source: SharedBytes,
        offset: usize,
        len: usize,
    ) -> Result<Self, ModelError> {
        let [rows, cols] = shape;
        if !dtype.is_quantized() {
            return Err(ModelError::InvalidConfig(
                "pilha de especialistas precisa de tipo quantizado",
            ));
        }
        if n_expert == 0 || rows == 0 || cols == 0 {
            return Err(ModelError::InvalidConfig(
                "pilha de especialistas com dimensão zero",
            ));
        }
        let block_values = dtype.block_values();
        if cols % block_values != 0 {
            return Err(ModelError::InvalidConfig(
                "colunas do especialista não são múltiplas do bloco",
            ));
        }
        let expert_bytes = (rows * cols / block_values)
            .checked_mul(dtype.block_bytes())
            .ok_or(ModelError::InvalidConfig(
                "tamanho de especialista excede usize",
            ))?;
        let total = expert_bytes
            .checked_mul(n_expert)
            .ok_or(ModelError::InvalidConfig("tamanho da pilha excede usize"))?;
        if len != total {
            return Err(ModelError::InvalidConfig(
                "bytes da pilha diferem do tamanho declarado",
            ));
        }
        let source_len = source.as_ref().as_ref().len();
        if offset.checked_add(total).is_none_or(|end| end > source_len) {
            return Err(ModelError::InvalidConfig(
                "faixa da pilha de especialistas fora da fonte",
            ));
        }
        let mut experts = Vec::with_capacity(n_expert);
        for index in 0..n_expert {
            let start = offset + index * expert_bytes;
            experts.push(Tensor::from_quantized_shared(
                dtype,
                Shape::new(vec![rows, cols]),
                Arc::clone(&source),
                start,
                expert_bytes,
            )?);
        }
        Ok(Self {
            dtype,
            shape,
            experts,
        })
    }

    /// Carrega uma pilha 3D quantizada de um tensor GGUF de um [`GgufSet`].
    ///
    /// `shape` é a forma `[linhas, colunas]` de um especialista; as dimensões
    /// do GGUF, na ordem `ne[0]` primeiro, precisam ser
    /// `[colunas, linhas, n_expert]`. Erros: tensor ausente, forma
    /// divergente, tipo não suportado ou tipo denso.
    pub fn from_gguf(
        set: &GgufSet,
        name: &str,
        shape: [usize; 2],
        n_expert: usize,
    ) -> Result<Self, ModelError> {
        let (_shard, info) = set
            .find_tensor(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
        let mut dims = Vec::with_capacity(info.dims().len());
        for &dim in info.dims().iter().rev() {
            let value = usize::try_from(dim)
                .map_err(|_| ModelError::InvalidConfig("dimensão do tensor excede usize"))?;
            dims.push(value);
        }
        let expected = vec![n_expert, shape[0], shape[1]];
        if dims != expected {
            return Err(ModelError::TensorShapeMismatch {
                name: name.to_owned(),
                expected,
                actual: dims,
            });
        }
        let ggml_type = info.ggml_type();
        let dtype = crate::weights::ggml_dtype(ggml_type).ok_or_else(|| {
            ModelError::UnsupportedTensorType {
                name: name.to_owned(),
                ggml_type,
            }
        })?;
        if !dtype.is_quantized() {
            return Err(ModelError::InvalidConfig(
                "tensor de especialistas precisa ser quantizado",
            ));
        }
        let (source, offset, len) = set.tensor_shared(name)?;
        Self::from_shared(dtype, shape, n_expert, source, offset, len)
    }

    /// Quantidade de especialistas na pilha.
    #[must_use]
    pub fn len(&self) -> usize {
        self.experts.len()
    }

    /// Indica se a pilha está vazia.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.experts.is_empty()
    }

    /// Forma `[linhas, colunas]` de cada especialista.
    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Tipo quantizado dos blocos.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Tensor do especialista `index`, ou `None` se fora da pilha.
    #[must_use]
    pub fn expert(&self, index: usize) -> Option<&Tensor> {
        self.experts.get(index)
    }

    /// Todos os tensores da pilha, na ordem dos especialistas.
    #[must_use]
    pub fn experts(&self) -> &[Tensor] {
        &self.experts
    }
}

/// Especialista compartilhado: FFN SiLU denso com gate sigmoide por token.
pub struct SharedExpert {
    /// Vetor `[n_embd]` de `ffn_gate_inp_shexp`.
    pub gate_inp: Vec<f32>,
    /// Matriz `[n_ff, n_embd]` de `ffn_gate_shexp`.
    pub gate: Tensor,
    /// Matriz `[n_ff, n_embd]` de `ffn_up_shexp`.
    pub up: Tensor,
    /// Matriz `[n_embd, n_ff]` de `ffn_down_shexp`.
    pub down: Tensor,
}
