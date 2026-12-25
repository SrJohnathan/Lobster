//! Catálogo de shaders WGSL do backend WGPU.
//!
//! Cada shader é compilado pelo próprio WGPU na criação do backend a partir do
//! texto embutido em tempo de compilação. Os arquivos em `shaders/*.wgsl` são
//! mantidos independentes dos do backend Vulkan, com o mesmo contrato de
//! bindings e parâmetros.

/// Pipeline de computação usado pelo backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ShaderKind {
    MatMulDense,
    MatMulQuant,
    RmsNorm,
    Rope,
    Swiglu,
    Add,
    AddBias,
    EmbeddingDense,
    EmbeddingQuant,
    AttentionScores,
    AttentionOutput,
    KvAppend,
    MatMulQ4K,
    MatMulQ6K,
}

impl ShaderKind {
    /// Quantidade total de pipelines compilados na criação do backend.
    pub(crate) const COUNT: usize = 14;

    /// Todas as variantes na ordem dos índices usados pelo cache de pipelines.
    pub(crate) const ALL: [Self; Self::COUNT] = [
        Self::MatMulDense,
        Self::MatMulQuant,
        Self::RmsNorm,
        Self::Rope,
        Self::Swiglu,
        Self::Add,
        Self::AddBias,
        Self::EmbeddingDense,
        Self::EmbeddingQuant,
        Self::AttentionScores,
        Self::AttentionOutput,
        Self::KvAppend,
        Self::MatMulQ4K,
        Self::MatMulQ6K,
    ];

    /// Índice estável no array de pipelines.
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::MatMulDense => 0,
            Self::MatMulQuant => 1,
            Self::RmsNorm => 2,
            Self::Rope => 3,
            Self::Swiglu => 4,
            Self::Add => 5,
            Self::AddBias => 6,
            Self::EmbeddingDense => 7,
            Self::EmbeddingQuant => 8,
            Self::AttentionScores => 9,
            Self::AttentionOutput => 10,
            Self::KvAppend => 11,
            Self::MatMulQ4K => 12,
            Self::MatMulQ6K => 13,
        }
    }

    /// Nome curto do shader para diagnóstico.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::MatMulDense => "mat_mul_dense",
            Self::MatMulQuant => "mat_mul_quant",
            Self::RmsNorm => "rms_norm",
            Self::Rope => "rope",
            Self::Swiglu => "swiglu",
            Self::Add => "add",
            Self::AddBias => "add_bias",
            Self::EmbeddingDense => "embedding_dense",
            Self::EmbeddingQuant => "embedding_quant",
            Self::AttentionScores => "attention_scores",
            Self::AttentionOutput => "attention_output",
            Self::KvAppend => "kv_append",
            Self::MatMulQ4K => "mat_mul_q4_k",
            Self::MatMulQ6K => "mat_mul_q6_k",
        }
    }
}

/// Retorna o código WGSL embutido do shader pedido.
pub(crate) fn source(kind: ShaderKind) -> &'static str {
    match kind {
        ShaderKind::MatMulDense => include_str!("../shaders/mat_mul_dense.wgsl"),
        ShaderKind::MatMulQuant => include_str!("../shaders/mat_mul_quant.wgsl"),
        ShaderKind::RmsNorm => include_str!("../shaders/rms_norm.wgsl"),
        ShaderKind::Rope => include_str!("../shaders/rope.wgsl"),
        ShaderKind::Swiglu => include_str!("../shaders/swiglu.wgsl"),
        ShaderKind::Add => include_str!("../shaders/add.wgsl"),
        ShaderKind::AddBias => include_str!("../shaders/add_bias.wgsl"),
        ShaderKind::EmbeddingDense => include_str!("../shaders/embedding_dense.wgsl"),
        ShaderKind::EmbeddingQuant => include_str!("../shaders/embedding_quant.wgsl"),
        ShaderKind::AttentionScores => include_str!("../shaders/attention_scores.wgsl"),
        ShaderKind::AttentionOutput => include_str!("../shaders/attention_output.wgsl"),
        ShaderKind::KvAppend => include_str!("../shaders/kv_append.wgsl"),
        ShaderKind::MatMulQ4K => include_str!("../shaders/mat_mul_q4_k.wgsl"),
        ShaderKind::MatMulQ6K => include_str!("../shaders/mat_mul_q6_k.wgsl"),
    }
}

#[cfg(test)]
mod tests {
    use super::{ShaderKind, source};

    #[test]
    fn todos_os_shaders_tem_fonte_wgsl_com_entry_point() {
        for kind in ShaderKind::ALL {
            let text = source(kind);
            assert!(!text.trim().is_empty(), "{}: shader vazio", kind.label());
            assert!(
                text.contains("@compute") && text.contains("fn main"),
                "{}: shader não declara @compute fn main",
                kind.label()
            );
        }
    }

    #[test]
    fn catalogo_tem_rotulos_e_indices_unicos() {
        let mut seen = [false; ShaderKind::COUNT];
        for kind in ShaderKind::ALL {
            let index = kind.index();
            assert!(index < ShaderKind::COUNT);
            assert!(!seen[index], "índice duplicado para {}", kind.label());
            seen[index] = true;
            assert!(!source(kind).is_empty());
        }
        assert!(seen.iter().all(|&value| value));
    }
}
