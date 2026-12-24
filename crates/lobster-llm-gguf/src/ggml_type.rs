//! Tipos de dados de tensor definidos pelo ggml.

/// Tipos de dados de tensor definidos pelo ggml.
///
/// Apenas tipos presentes em arquivos GGUF atuais e com layout conhecido são
/// representados. Identificadores removidos (como Q4_2 e Q4_3) ou desconhecidos
/// são rejeitados no parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    /// Float de 32 bits.
    F32,
    /// Float de 16 bits.
    F16,
    /// Quantizado Q4_0 (32 valores, 18 bytes).
    Q4_0,
    /// Quantizado Q4_1 (32 valores, 20 bytes).
    Q4_1,
    /// Quantizado Q5_0 (32 valores, 22 bytes).
    Q5_0,
    /// Quantizado Q5_1 (32 valores, 24 bytes).
    Q5_1,
    /// Quantizado Q8_0 (32 valores, 34 bytes).
    Q8_0,
    /// Quantizado Q8_1 (32 valores, 36 bytes).
    Q8_1,
    /// Quantizado Q2_K (256 valores, 84 bytes).
    Q2_K,
    /// Quantizado Q3_K (256 valores, 110 bytes).
    Q3_K,
    /// Quantizado Q4_K (256 valores, 144 bytes).
    Q4_K,
    /// Quantizado Q5_K (256 valores, 176 bytes).
    Q5_K,
    /// Quantizado Q6_K (256 valores, 210 bytes).
    Q6_K,
    /// Quantizado Q8_K (256 valores, 292 bytes).
    Q8_K,
    /// Quantizado IQ2_XXS (256 valores, 66 bytes).
    IQ2_XXS,
    /// Quantizado IQ2_XS (256 valores, 74 bytes).
    IQ2_XS,
    /// Quantizado IQ3_XXS (256 valores, 98 bytes).
    IQ3_XXS,
    /// Quantizado IQ1_S (256 valores, 50 bytes).
    IQ1_S,
    /// Quantizado IQ4_NL (32 valores, 18 bytes).
    IQ4_NL,
    /// Quantizado IQ3_S (256 valores, 110 bytes).
    IQ3_S,
    /// Quantizado IQ2_S (256 valores, 82 bytes).
    IQ2_S,
    /// Quantizado IQ4_XS (256 valores, 136 bytes).
    IQ4_XS,
    /// Inteiro com sinal de 8 bits.
    I8,
    /// Inteiro com sinal de 16 bits.
    I16,
    /// Inteiro com sinal de 32 bits.
    I32,
    /// Inteiro com sinal de 64 bits.
    I64,
    /// Float de 64 bits.
    F64,
    /// Quantizado IQ1_M (256 valores, 56 bytes).
    IQ1_M,
    /// BFloat16.
    BF16,
    /// Quantizado ternário TQ1_0 (256 valores, 54 bytes).
    TQ1_0,
    /// Quantizado ternário TQ2_0 (256 valores, 66 bytes).
    TQ2_0,
    /// Quantizado MXFP4 (32 valores, 17 bytes).
    MXFP4,
    /// Quantizado NVFP4 (64 valores, 36 bytes).
    NVFP4,
    /// Quantizado Q1_0 (128 valores, 18 bytes).
    Q1_0,
    /// Quantizado Q2_0 (64 valores, 18 bytes).
    Q2_0,
    /// Float8 E4M3.
    F8_E4M3,
    /// Quantizado ternário PTQ1_0 (128 valores, 28 bytes).
    PTQ1_0,
}

impl GgmlType {
    /// Converte o identificador numérico do ggml no tipo correspondente.
    ///
    /// Retorna `None` para identificadores desconhecidos ou removidos.
    #[must_use]
    pub fn from_i32(id: i32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2_K),
            11 => Some(Self::Q3_K),
            12 => Some(Self::Q4_K),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            15 => Some(Self::Q8_K),
            16 => Some(Self::IQ2_XXS),
            17 => Some(Self::IQ2_XS),
            18 => Some(Self::IQ3_XXS),
            19 => Some(Self::IQ1_S),
            20 => Some(Self::IQ4_NL),
            21 => Some(Self::IQ3_S),
            22 => Some(Self::IQ2_S),
            23 => Some(Self::IQ4_XS),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            27 => Some(Self::I64),
            28 => Some(Self::F64),
            29 => Some(Self::IQ1_M),
            30 => Some(Self::BF16),
            34 => Some(Self::TQ1_0),
            35 => Some(Self::TQ2_0),
            39 => Some(Self::MXFP4),
            40 => Some(Self::NVFP4),
            41 => Some(Self::Q1_0),
            42 => Some(Self::Q2_0),
            43 => Some(Self::F8_E4M3),
            143 => Some(Self::PTQ1_0),
            _ => None,
        }
    }

    /// Nome curto do tipo, equivalente ao usado pelo ggml.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q8_1 => "q8_1",
            Self::Q2_K => "q2_K",
            Self::Q3_K => "q3_K",
            Self::Q4_K => "q4_K",
            Self::Q5_K => "q5_K",
            Self::Q6_K => "q6_K",
            Self::Q8_K => "q8_K",
            Self::IQ2_XXS => "iq2_xxs",
            Self::IQ2_XS => "iq2_xs",
            Self::IQ3_XXS => "iq3_xxs",
            Self::IQ1_S => "iq1_s",
            Self::IQ4_NL => "iq4_nl",
            Self::IQ3_S => "iq3_s",
            Self::IQ2_S => "iq2_s",
            Self::IQ4_XS => "iq4_xs",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::IQ1_M => "iq1_m",
            Self::BF16 => "bf16",
            Self::TQ1_0 => "tq1_0",
            Self::TQ2_0 => "tq2_0",
            Self::MXFP4 => "mxfp4",
            Self::NVFP4 => "nvfp4",
            Self::Q1_0 => "q1_0",
            Self::Q2_0 => "q2_0",
            Self::F8_E4M3 => "f8_e4m3",
            Self::PTQ1_0 => "ptq1_0",
        }
    }

    /// Quantidade de valores por bloco do tipo (1 para tipos não quantizados).
    #[must_use]
    pub fn block_size(self) -> u64 {
        match self {
            Self::F32
            | Self::F16
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F64
            | Self::BF16
            | Self::F8_E4M3 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4_NL
            | Self::MXFP4 => 32,
            Self::NVFP4 | Self::Q2_0 => 64,
            Self::Q1_0 | Self::PTQ1_0 => 128,
            _ => 256,
        }
    }

    /// Tamanho em bytes de um bloco completo do tipo.
    #[must_use]
    pub fn type_size(self) -> u64 {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::I16 | Self::BF16 => 2,
            Self::F64 | Self::I64 => 8,
            Self::I8 | Self::F8_E4M3 => 1,
            Self::Q4_0 | Self::IQ4_NL => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ3_S => 110,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
            Self::IQ1_M => 56,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
            Self::MXFP4 => 17,
            Self::NVFP4 => 36,
            Self::Q1_0 => 18,
            Self::Q2_0 => 18,
            Self::PTQ1_0 => 28,
        }
    }
}
