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
    MatGroup,
    MatGroupMulti,
    RopePair,
    MatGroupMulti32,
    KvScatter,
    GeluMul,
    RopeTable,
    CopyRows,
    AttentionFlashWide,
    MatMulDenseF16,
    MatMulDenseF16Multi,
    MatMulQ8_0,
    QuantizeQ8_0,
    RmsNormGrouped,
    HcSigmoidMix,
    HcCombine,
    SiluScaled,
    DeltaConvSilu,
    L2NormHeads,
    DeltaGates,
    DeltaRecurrence,
    GatedNormHeads,
    RmsNormHeads,
    RopeTablePartial,
    KvWriteQ4_0,
    SigmoidMul,
    IndexerScore,
    IndexerPool,
    AttentionSelectedQ4_0,
    DotF32Rows,
    HcSigmoidMixBatch,
    HcCombineBatch,
    ArgmaxRows,
}

impl ShaderKind {
    /// Quantidade total de pipelines compilados na criação do backend.
    pub(crate) const COUNT: usize = 51;

    /// Quantidade de operandos por despacho (bindings 1..=8); o binding 0 é
    /// sempre o bloco de parâmetros.
    pub(crate) const OPERAND_SLOTS: usize = 8;

    /// Quantidade total de bindings do layout (parâmetros + operandos).
    pub(crate) const BINDING_COUNT: usize = Self::OPERAND_SLOTS + 1;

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
        Self::MatGroup,
        Self::MatGroupMulti,
        Self::RopePair,
        Self::MatGroupMulti32,
        Self::KvScatter,
        Self::GeluMul,
        Self::RopeTable,
        Self::CopyRows,
        Self::AttentionFlashWide,
        Self::MatMulDenseF16,
        Self::MatMulDenseF16Multi,
        Self::MatMulQ8_0,
        Self::QuantizeQ8_0,
        Self::RmsNormGrouped,
        Self::HcSigmoidMix,
        Self::HcCombine,
        Self::SiluScaled,
        Self::DeltaConvSilu,
        Self::L2NormHeads,
        Self::DeltaGates,
        Self::DeltaRecurrence,
        Self::GatedNormHeads,
        Self::RmsNormHeads,
        Self::RopeTablePartial,
        Self::KvWriteQ4_0,
        Self::SigmoidMul,
        Self::IndexerScore,
        Self::IndexerPool,
        Self::AttentionSelectedQ4_0,
        Self::DotF32Rows,
        Self::HcSigmoidMixBatch,
        Self::HcCombineBatch,
        Self::ArgmaxRows,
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
            Self::MatGroup => 18,
            Self::MatGroupMulti => 19,
            Self::RopePair => 20,
            Self::MatGroupMulti32 => 21,
            Self::KvScatter => 22,
            Self::GeluMul => 23,
            Self::RopeTable => 24,
            Self::CopyRows => 25,
            Self::AttentionFlashWide => 26,
            Self::MatMulDenseF16 => 27,
            Self::MatMulDenseF16Multi => 28,
            Self::MatMulQ8_0 => 29,
            Self::QuantizeQ8_0 => 30,
            Self::RmsNormGrouped => 31,
            Self::HcSigmoidMix => 32,
            Self::HcCombine => 33,
            Self::SiluScaled => 34,
            Self::DeltaConvSilu => 35,
            Self::L2NormHeads => 36,
            Self::DeltaGates => 37,
            Self::DeltaRecurrence => 38,
            Self::GatedNormHeads => 39,
            Self::RmsNormHeads => 40,
            Self::RopeTablePartial => 41,
            Self::KvWriteQ4_0 => 42,
            Self::SigmoidMul => 43,
            Self::IndexerScore => 44,
            Self::IndexerPool => 45,
            Self::AttentionSelectedQ4_0 => 46,
            Self::DotF32Rows => 47,
            Self::HcSigmoidMixBatch => 48,
            Self::HcCombineBatch => 49,
            Self::ArgmaxRows => 50,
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
            Self::MatGroup => "mat_group",
            Self::MatGroupMulti => "mat_group_multi",
            Self::RopePair => "rope_pair",
            Self::MatGroupMulti32 => "mat_group_multi32",
            Self::KvScatter => "kv_scatter",
            Self::GeluMul => "gelu_mul",
            Self::RopeTable => "rope_table",
            Self::CopyRows => "copy_rows",
            Self::AttentionFlashWide => "attention_flash_wide",
            Self::MatMulDenseF16 => "mat_mul_dense_f16",
            Self::MatMulDenseF16Multi => "mat_mul_dense_f16_multi",
            Self::MatMulQ8_0 => "mat_mul_q8_0",
            Self::QuantizeQ8_0 => "quantize_q8_0",
            Self::RmsNormGrouped => "rms_norm_grouped",
            Self::HcSigmoidMix => "hc_sigmoid_mix",
            Self::HcCombine => "hc_combine",
            Self::SiluScaled => "silu_scaled",
            Self::DeltaConvSilu => "delta_conv_silu",
            Self::L2NormHeads => "l2_norm_heads",
            Self::DeltaGates => "delta_gates",
            Self::DeltaRecurrence => "delta_recurrence",
            Self::GatedNormHeads => "gated_norm_heads",
            Self::RmsNormHeads => "rms_norm_heads",
            Self::RopeTablePartial => "rope_table_partial",
            Self::KvWriteQ4_0 => "kv_write_q4_0",
            Self::SigmoidMul => "sigmoid_mul",
            Self::IndexerScore => "indexer_score",
            Self::IndexerPool => "indexer_pool",
            Self::AttentionSelectedQ4_0 => "attention_selected_q4_0",
            Self::DotF32Rows => "dot_f32_rows",
            Self::HcSigmoidMixBatch => "hc_sigmoid_mix_batch",
            Self::HcCombineBatch => "hc_combine_batch",
            Self::ArgmaxRows => "argmax_rows",
        }
    }

    /// Máscaras de leitura e escrita dos slots de operandos (bits 0..7
    /// correspondem aos bindings 1..8).
    ///
    /// Usadas pelo rastreador de barreiras do plano para só emitir barreiras
    /// quando dois comandos consecutivos acessam o mesmo buffer com conflito.
    pub(crate) const fn slot_access(self) -> (u16, u16) {
        match self {
            Self::MatMulDense
            | Self::MatMulQuant
            | Self::MatMulQ4K
            | Self::MatMulQ6K
            | Self::MatMulDenseMulti
            | Self::MatMulDenseF16
            | Self::MatMulDenseF16Multi
            | Self::MatMulQ8_0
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
            Self::AttentionFlash | Self::AttentionFlashWide => (0b0111, 0b1000),
            // Pesos (slots 0..2), entrada (3) e residual (7) lidos; saídas
            // nos slots 4..6. O residual só é lido no modo epílogo, mas a
            // máscara conservadora pode custar uma barreira extra quando o
            // slot aponta para o buffer fictício compartilhado.
            Self::MatGroup | Self::MatGroupMulti | Self::MatGroupMulti32 => {
                (0b1000_1111, 0b0111_0000)
            }
            // Ambos os tensores são rotacionados no lugar (slots 0 e 1).
            Self::RopePair => (0b0011, 0b0011),
            // Fontes K/V lidas (slots 0 e 2); destinos do cache escritos
            // (slots 1 e 3).
            Self::KvScatter => (0b0101, 0b1010),
            // Gate e up lidos; saída no terceiro slot.
            Self::GeluMul => (0b0011, 0b0100),
            // Dados rotacionados no lugar (slot 0) com tabela no slot 1.
            Self::RopeTable => (0b0011, 0b0001),
            // Origem lida no slot 0; destino escrito no slot 1.
            Self::CopyRows => (0b0001, 0b0010),
            // Ativação F32 lida no slot 0; blocos Q8_0 escritos no slot 1.
            Self::QuantizeQ8_0 => (0b0001, 0b0010),
            // Entrada e gama lidas (slots 0 e 1); saída no slot 2.
            Self::RmsNormGrouped | Self::HcSigmoidMix | Self::HcSigmoidMixBatch => (0b0011, 0b0100),
            // Residual e bloco/injeção lidos; residual reescrito no lugar.
            Self::HcCombine | Self::HcCombineBatch => (0b0111, 0b0001),
            // Entrada lida no slot 0; saída no slot 1.
            Self::SiluScaled => (0b0001, 0b0010),
            // Entrada, peso e histórico lidos; histórico e saída escritos.
            Self::DeltaConvSilu => (0b0111, 0b1100),
            // Vetor normalizado no lugar.
            Self::L2NormHeads => (0b0001, 0b0001),
            // Bruto, dt e ssm_a lidos; beta e gate escritos.
            Self::DeltaGates => (0b0111, 0b0001_1000),
            // Estado lido/reescrito (slot 0), entradas lidas (1..5) e saída
            // escrita no slot 6.
            Self::DeltaRecurrence => (0b0011_1111, 0b0100_0001),
            // Entrada, gate e gama lidos; saída no slot 3.
            Self::GatedNormHeads => (0b0111, 0b1000),
            // Entrada e gama lidas (slots 0 e 1); saída no slot 2.
            Self::RmsNormHeads | Self::SigmoidMul | Self::IndexerScore => (0b0011, 0b0100),
            // Dados rotacionados no lugar (slot 0) com tabela no slot 1.
            Self::RopeTablePartial => (0b0011, 0b0001),
            // K/V F32 lidos (slots 0 e 1); caches q4_0 escritos (slots 2 e 3).
            Self::KvWriteQ4_0 => (0b0011, 0b1100),
            // Chave crua, gama e tabela lidas; chave agrupada no slot 3.
            Self::IndexerPool => (0b0111, 0b1000),
            // Query, K, V e células lidos; saída no slot 4.
            Self::AttentionSelectedQ4_0 => (0b0000_1111, 0b0001_0000),
            // Peso e entrada lidos; saída no slot 2.
            Self::DotF32Rows => (0b0011, 0b0100),
            // Logits lidos no slot 0; saída no slot 1.
            Self::ArgmaxRows => (0b0001, 0b0010),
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
