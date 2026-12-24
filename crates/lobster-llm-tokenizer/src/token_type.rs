//! Tipos de token do GGUF (`tokenizer.ggml.token_type`).

/// Tipo de um token, equivalente a `llama_token_type` no GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    /// Não definido ou valor desconhecido no arquivo (0).
    Undefined,
    /// Token normal do vocabulário (1).
    Normal,
    /// Token desconhecido, como `<unk>` (2).
    Unknown,
    /// Token de controle, como `<s>` e `</s>` (3).
    Control,
    /// Token definido pelo usuário, como tokens especiais adicionados (4).
    UserDefined,
    /// Token não utilizado (5).
    Unused,
    /// Token que representa um byte individual, como `<0x80>` (6).
    Byte,
}

impl TokenType {
    /// Converte o valor inteiro do GGUF no tipo correspondente.
    ///
    /// Valores desconhecidos são tratados como [`TokenType::Undefined`], mesma
    /// convenção do llama.cpp.
    #[must_use]
    pub fn from_i32(value: i32) -> Self {
        match value {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Undefined,
        }
    }

    /// Nome do tipo para exibição e diagnóstico.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Undefined => "undefined",
            Self::Normal => "normal",
            Self::Unknown => "unknown",
            Self::Control => "control",
            Self::UserDefined => "user_defined",
            Self::Unused => "unused",
            Self::Byte => "byte",
        }
    }
}
