//! Catálogo de shaders e acesso ao SPIR-V 1.0 gerado em tempo de build.
//!
//! Os shaders WGSL vivem em `shaders/*.wgsl` e são traduzidos para SPIR-V por
//! `build.rs` com `naga` (Rust puro, sem compilador externo). Em tempo de
//! execução o backend apenas referencia os arrays `[u32]` gerados; não há
//! tradução nem alocação de shaders na criação do backend.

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
    MatMulQ4K,
    MatMulQ6K,
    MatMulDenseMulti,
    MatMulQuantMulti,
    MatMulQ4KMulti,
    MatMulQ6KMulti,
    AttentionFlash,
}

impl ShaderKind {
    /// Quantidade total de pipelines compilados na criação do backend.
    pub(crate) const COUNT: usize = 18;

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
        Self::MatMulQ4K,
        Self::MatMulQ6K,
        Self::MatMulDenseMulti,
        Self::MatMulQuantMulti,
        Self::MatMulQ4KMulti,
        Self::MatMulQ6KMulti,
        Self::AttentionFlash,
    ];

    /// Índice estável no array de pipelines e de módulos SPIR-V.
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
            Self::MatMulQ4K => 11,
            Self::MatMulQ6K => 12,
            Self::MatMulDenseMulti => 13,
            Self::MatMulQuantMulti => 14,
            Self::MatMulQ4KMulti => 15,
            Self::MatMulQ6KMulti => 16,
            Self::AttentionFlash => 17,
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
            Self::MatMulQ4K => "mat_mul_q4_k",
            Self::MatMulQ6K => "mat_mul_q6_k",
            Self::MatMulDenseMulti => "mat_mul_dense_multi",
            Self::MatMulQuantMulti => "mat_mul_quant_multi",
            Self::MatMulQ4KMulti => "mat_mul_q4_k_multi",
            Self::MatMulQ6KMulti => "mat_mul_q6_k_multi",
            Self::AttentionFlash => "attention_flash",
        }
    }

    /// Máscaras de leitura e escrita dos slots de operandos (bits 0..3
    /// correspondem aos bindings 1..4).
    ///
    /// Usadas pelo rastreador de barreiras do plano para só emitir barreiras
    /// quando dois comandos consecutivos acessam o mesmo buffer com conflito.
    pub(crate) const fn slot_access(self) -> (u8, u8) {
        match self {
            Self::MatMulDense
            | Self::MatMulQuant
            | Self::MatMulQ4K
            | Self::MatMulQ6K
            | Self::MatMulDenseMulti
            | Self::MatMulQuantMulti
            | Self::MatMulQ4KMulti
            | Self::MatMulQ6KMulti
            | Self::RmsNorm
            | Self::Swiglu
            | Self::Add
            | Self::EmbeddingDense
            | Self::EmbeddingQuant
            | Self::AttentionScores
            | Self::AttentionOutput => (0b0011, 0b0100),
            // Entrada e viés lidos; a saída é a própria entrada.
            Self::AddBias => (0b0011, 0b0001),
            // RoPE opera no lugar sobre o slot 0.
            Self::Rope => (0b0001, 0b0001),
            // Query, chaves e valores lidos; saída no quarto slot.
            Self::AttentionFlash => (0b0111, 0b1000),
        }
    }
}

// Gerado por build.rs a partir de `shaders/*.wgsl` na mesma ordem de `ALL`.
include!(concat!(env!("OUT_DIR"), "/spirv_shaders.rs"));

/// Retorna as palavras SPIR-V 1.0 (alinhadas em 4 bytes) do shader pedido.
pub(crate) fn spirv_words(kind: ShaderKind) -> &'static [u32] {
    SPIRV[kind.index()]
}

#[cfg(test)]
mod tests {
    use super::{ShaderKind, spirv_words};

    #[test]
    fn todos_os_shaders_tem_spirv_1_0_valido() {
        for kind in ShaderKind::ALL {
            let words = spirv_words(kind);
            assert!(
                words.len() >= 5,
                "{}: módulo SPIR-V curto demais",
                kind.label()
            );
            // Cabeçalho SPIR-V: magic, versão 1.0, schema reservado zero e id
            // bound positivo.
            assert_eq!(
                words[0],
                0x0723_0203,
                "{}: magic SPIR-V inválido",
                kind.label()
            );
            assert_eq!(
                words[1],
                0x0001_0000,
                "{}: versão SPIR-V deveria ser 1.0",
                kind.label()
            );
            assert_eq!(words[4], 0, "{}: schema SPIR-V inválido", kind.label());
            assert!(
                words[3] > 0,
                "{}: id bound SPIR-V deve ser positivo",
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
            assert!(!spirv_words(kind).is_empty());
        }
        assert!(seen.iter().all(|&value| value));
    }
}
