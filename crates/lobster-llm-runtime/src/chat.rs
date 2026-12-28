//! Templates de conversa para transformar mensagens em prompt de texto.
//!
//! O GGUF traz `tokenizer.chat_template` em Jinja; neste estágio o runtime
//! reconhece os formatos mais comuns (tags de papel do TinyLlama/Llama e
//! ChatML usado por Qwen) e rejeita templates desconhecidos com
//! [`RuntimeError::UnsupportedChatTemplate`], em vez de renderizar errado.

use lobster_llm_gguf::GgufFile;

use crate::error::RuntimeError;

/// Papel de uma mensagem de conversa.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Instrução de sistema.
    System,
    /// Mensagem do usuário.
    User,
    /// Resposta do assistente.
    Assistant,
}

impl Role {
    /// Nome usado no template (`system`, `user`, `assistant`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// Mensagem de conversa com papel e conteúdo textual.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// Papel da mensagem.
    pub role: Role,
    /// Conteúdo textual.
    pub content: String,
}

impl ChatMessage {
    /// Cria uma mensagem com papel e conteúdo.
    #[must_use]
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    /// Mensagem de sistema.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    /// Mensagem do usuário.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    /// Mensagem do assistente.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }
}

/// Template de conversa reconhecido.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTemplate {
    /// Tags `<|system|>`, `<|user|>`, `<|assistant|>` (TinyLlama/Llama chat),
    /// com o texto do token EOS ao final de cada mensagem.
    RoleTags {
        /// Texto do token EOS usado após cada mensagem (ex.: `</s>`).
        eos_token: String,
    },
    /// ChatML: `<|im_start|>papel\nconteúdo<|im_end|>\n`.
    ChatMl,
    /// Turnos Gemma 4 com o papel `model` para respostas.
    Gemma4,
    /// Qwen4 em texto puro: sistema de esforço de raciocínio fixo em `high`,
    /// mensagens ChatML e bloco `<think>` na resposta e no prompt de geração.
    /// Tools e parâmetros de raciocínio configuráveis ficam para o template
    /// Jinja completo.
    Qwen4,
}

impl ChatTemplate {
    /// Detecta o template a partir dos metadados do GGUF.
    ///
    /// `eos_token` é o texto do token EOS do tokenizer (usado pelo template
    /// de tags de papel).
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::UnsupportedChatTemplate`] se o GGUF não tiver
    /// `tokenizer.chat_template` ou se o template não for reconhecido.
    pub fn from_gguf(gguf: &GgufFile, eos_token: &str) -> Result<Self, RuntimeError> {
        let template = gguf
            .metadata()
            .get_str("tokenizer.chat_template")
            .ok_or(RuntimeError::UnsupportedChatTemplate)?;
        Self::from_jinja(template, eos_token)
    }

    /// Detecta o template a partir do texto Jinja.
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::UnsupportedChatTemplate`] para templates fora
    /// dos formatos reconhecidos.
    pub fn from_jinja(template: &str, eos_token: &str) -> Result<Self, RuntimeError> {
        if template.contains("<|turn>") && template.contains("<turn|>") {
            return Ok(Self::Gemma4);
        }
        if template.contains("<think>")
            && template.contains("Reasoning effort is set to")
            && template.contains("<|im_start|>")
        {
            return Ok(Self::Qwen4);
        }
        if template.contains("<|im_start|>") && template.contains("<|im_end|>") {
            return Ok(Self::ChatMl);
        }
        if template.contains("<|system|>")
            && template.contains("<|user|>")
            && template.contains("<|assistant|>")
        {
            return Ok(Self::RoleTags {
                eos_token: eos_token.to_owned(),
            });
        }
        Err(RuntimeError::UnsupportedChatTemplate)
    }

    /// Renderiza as mensagens em um prompt de texto.
    ///
    /// `add_generation_prompt` acrescenta o marcador que abre a resposta do
    /// assistente (ex.: `<|assistant|>` ou `<|im_start|>assistant\n`).
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::InvalidChat`] se a lista de mensagens estiver
    /// vazia.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String, RuntimeError> {
        if messages.is_empty() {
            return Err(RuntimeError::InvalidChat("lista de mensagens vazia"));
        }
        let mut prompt = String::new();
        match self {
            Self::Gemma4 => {
                for message in messages {
                    let role = match message.role {
                        Role::Assistant => "model",
                        role => role.as_str(),
                    };
                    prompt.push_str("<|turn>");
                    prompt.push_str(role);
                    prompt.push('\n');
                    prompt.push_str(&message.content);
                    prompt.push_str("<turn|>\n");
                }
                if add_generation_prompt {
                    prompt.push_str("<|turn>model\n");
                }
            }
            Self::RoleTags { eos_token } => {
                for (index, message) in messages.iter().enumerate() {
                    prompt.push_str("<|");
                    prompt.push_str(message.role.as_str());
                    prompt.push_str("|>\n");
                    prompt.push_str(&message.content);
                    prompt.push_str(eos_token);
                    if add_generation_prompt && index + 1 == messages.len() {
                        prompt.push_str("<|assistant|>");
                    }
                }
            }
            Self::ChatMl => {
                for message in messages {
                    prompt.push_str("<|im_start|>");
                    prompt.push_str(message.role.as_str());
                    prompt.push('\n');
                    prompt.push_str(&message.content);
                    prompt.push_str("<|im_end|>\n");
                }
                if add_generation_prompt {
                    prompt.push_str("<|im_start|>assistant\n");
                }
            }
            Self::Qwen4 => {
                prompt.push_str("<|im_start|>system\n");
                prompt.push_str("Reasoning effort is set to high.");
                prompt.push_str("<|im_end|>\n");
                for message in messages {
                    match message.role {
                        Role::Assistant => {
                            prompt.push_str("<|im_start|>assistant\n<think></think>");
                            prompt.push_str(message.content.trim());
                            prompt.push_str("<|im_end|>\n");
                        }
                        role => {
                            prompt.push_str("<|im_start|>");
                            prompt.push_str(role.as_str());
                            prompt.push('\n');
                            prompt.push_str(&message.content);
                            prompt.push_str("<|im_end|>\n");
                        }
                    }
                }
                if add_generation_prompt {
                    prompt.push_str("<|im_start|>assistant\n<think>");
                }
            }
        }
        Ok(prompt)
    }
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod tests;
