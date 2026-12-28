//! Templates de conversa para transformar mensagens em prompt de texto.
//!
//! O GGUF traz `tokenizer.chat_template` em Jinja; neste estágio o runtime
//! reconhece os formatos mais comuns (tags de papel do TinyLlama/Llama e
//! ChatML usado por Qwen) e rejeita templates desconhecidos com
//! [`RuntimeError::UnsupportedChatTemplate`], em vez de renderizar errado.

use lobster_llm_gguf::GgufFile;

pub use crate::chat_qwen4::{ChatRenderOptions, ReasoningEffort, ToolCall, ToolDefinition};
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
    /// Resultado de uma chamada de ferramenta.
    Tool,
}

impl Role {
    /// Nome usado no template (`system`, `user`, `assistant`, `tool`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// Mensagem de conversa com papel, conteúdo e metadados opcionais.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    /// Papel da mensagem.
    pub role: Role,
    /// Conteúdo textual.
    pub content: String,
    /// Raciocínio do assistente (usado pelo template Qwen4).
    pub reasoning: Option<String>,
    /// Chamadas de ferramenta produzidas pelo assistente.
    pub tool_calls: Vec<ToolCall>,
    /// Identificador da chamada respondida por uma mensagem `tool`.
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// Cria uma mensagem com papel e conteúdo.
    #[must_use]
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Define o raciocínio do assistente.
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }

    /// Define as chamadas de ferramenta do assistente.
    #[must_use]
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = tool_calls;
        self
    }

    /// Define o identificador da chamada respondida.
    #[must_use]
    pub fn with_tool_call_id(mut self, id: impl Into<String>) -> Self {
        self.tool_call_id = Some(id.into());
        self
    }

    /// Mensagem de resultado de ferramenta.
    #[must_use]
    pub fn tool(id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::new(Role::Tool, content).with_tool_call_id(id)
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
    /// Template Jinja arbitrário renderizado pelo `minijinja`; guarda o texto
    /// de `tokenizer.chat_template`. Cobre formatos fora dos atalhos acima e
    /// templates com tools, raciocínio, macros ou ordenação de mensagens.
    Jinja(String),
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
        if crate::chat_jinja::compiles(template) {
            return Ok(Self::Jinja(template.to_owned()));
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
        self.render_with_options(
            messages,
            add_generation_prompt,
            &ChatRenderOptions::default(),
        )
    }

    /// Renderiza usando opções de raciocínio e ferramentas (template Qwen4).
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::InvalidChat`] para mensagens vazias,
    /// opções de raciocínio conflitantes ou tools em template não-Qwen4.
    pub fn render_with_options(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        options: &ChatRenderOptions,
    ) -> Result<String, RuntimeError> {
        if messages.is_empty() {
            return Err(RuntimeError::InvalidChat("lista de mensagens vazia"));
        }
        if *self == Self::Qwen4 {
            return crate::chat_qwen4::render(messages, add_generation_prompt, options);
        }
        if let Self::Jinja(source) = self {
            return crate::chat_jinja::render_jinja(
                source,
                messages,
                add_generation_prompt,
                options,
            );
        }
        if !options.tools.is_empty() {
            return Err(RuntimeError::InvalidChat(
                "tools suportadas apenas no template Qwen4",
            ));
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
            Self::Qwen4 => unreachable!("Qwen4 é renderizado por chat_qwen4"),
            Self::Jinja(_) => unreachable!("Jinja é renderizado por chat_jinja"),
        }
        Ok(prompt)
    }
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod tests;
