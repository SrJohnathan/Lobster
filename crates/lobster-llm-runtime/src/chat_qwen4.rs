//! Template Qwen4 em texto puro: raciocínio (esforço/preserva) e tools.

use serde_json::{Value, json};

use crate::chat::{ChatMessage, Role};
use crate::error::RuntimeError;

/// Esforço de raciocínio aceito pelo template Qwen4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// `xhigh`
    XHigh,
    /// `high` (padrão do template).
    High,
    /// `low`
    Low,
    /// `off` (sem bloco de raciocínio na resposta).
    Off,
}

impl ReasoningEffort {
    /// Texto usado no template.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

/// Definição de ferramenta exposta ao modelo.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDefinition {
    /// Nome da função.
    pub name: String,
    /// Descrição da função.
    pub description: String,
    /// Esquema JSON dos parâmetros.
    pub parameters: Value,
}

/// Chamada de ferramenta produzida pelo assistente.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// Identificador opcional para casar com a resposta `tool`.
    pub id: Option<String>,
    /// Nome da função chamada.
    pub name: String,
    /// Argumentos nomeados (em ordem).
    pub arguments: Vec<(String, Value)>,
}

/// Opções de renderização do template de conversa.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRenderOptions {
    /// Esforço de raciocínio; `None` equivale a `high`.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Liga/desliga o raciocínio; conflitos com `reasoning_effort` geram erro.
    pub enable_thinking: Option<bool>,
    /// Mantém o raciocínio de turnos antigos no prompt (padrão `true`).
    pub preserve_thinking: bool,
    /// Ferramentas disponíveis.
    pub tools: Vec<ToolDefinition>,
}

impl Default for ChatRenderOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: None,
            enable_thinking: None,
            preserve_thinking: true,
            tools: Vec::new(),
        }
    }
}

impl ChatRenderOptions {
    /// Esforço de raciocínio efetivo como o template Qwen4 resolve.
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::InvalidChat`] para combinações conflitantes de
    /// `enable_thinking` e `reasoning_effort`.
    pub fn resolved_effort(&self) -> Result<ReasoningEffort, RuntimeError> {
        resolve_effort(self)
    }
}

// Resolve o esforço efetivo como o template Jinja do Qwen4.
fn resolve_effort(options: &ChatRenderOptions) -> Result<ReasoningEffort, RuntimeError> {
    if options.enable_thinking == Some(true)
        && options.reasoning_effort == Some(ReasoningEffort::Off)
    {
        return Err(RuntimeError::InvalidChat(
            "enable_thinking conflita com reasoning_effort",
        ));
    }
    if options.enable_thinking == Some(false) {
        if matches!(options.reasoning_effort, Some(effort) if effort != ReasoningEffort::Off) {
            return Err(RuntimeError::InvalidChat(
                "enable_thinking conflita com reasoning_effort",
            ));
        }
        return Ok(ReasoningEffort::Off);
    }
    Ok(options.reasoning_effort.unwrap_or(ReasoningEffort::High))
}

// Renderiza a lista de tools no bloco de sistema do template.
fn render_tools(prompt: &mut String, tools: &[ToolDefinition]) {
    prompt.push_str(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let value = json!({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
        });
        prompt.push_str(&value.to_string());
        prompt.push('\n');
    }
    prompt.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
}

// Renderiza as chamadas de ferramenta de uma mensagem do assistente.
fn render_tool_calls(prompt: &mut String, calls: &[ToolCall]) {
    for call in calls {
        prompt.push_str("<tool_call>\n<function=");
        prompt.push_str(&call.name);
        prompt.push_str(">\n");
        for (name, value) in &call.arguments {
            prompt.push_str("<parameter=");
            prompt.push_str(name);
            prompt.push_str(">\n");
            match value {
                Value::String(text) => prompt.push_str(text),
                other => prompt.push_str(&other.to_string()),
            }
            prompt.push_str("\n</parameter>\n");
        }
        prompt.push_str("</function>\n</tool_call>");
    }
}

/// Renderiza mensagens no template Qwen4 em texto puro.
///
/// Mesmo formato do template Jinja do GGUF para mensagens de texto, com
/// `reasoning_effort`, `enable_thinking`, `preserve_thinking` e tools.
///
/// # Errors
///
/// Retorna [`RuntimeError::InvalidChat`] para combinações inválidas de
/// raciocínio ou lista de mensagens vazia.
pub(crate) fn render(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    options: &ChatRenderOptions,
) -> Result<String, RuntimeError> {
    if messages.is_empty() {
        return Err(RuntimeError::InvalidChat("lista de mensagens vazia"));
    }
    let effort = resolve_effort(options)?;
    let mut prompt = String::new();
    prompt.push_str("<|im_start|>system\nReasoning effort is set to ");
    prompt.push_str(effort.as_str());
    prompt.push('.');
    if !options.tools.is_empty() {
        prompt.push_str("\n\n");
        render_tools(&mut prompt, &options.tools);
    }
    prompt.push_str("<|im_end|>\n");
    let last_user = messages
        .iter()
        .rposition(|message| message.role == Role::User);
    for (index, message) in messages.iter().enumerate() {
        match message.role {
            Role::Assistant => {
                let hidden =
                    !options.preserve_thinking && last_user.is_some_and(|user| index < user);
                let reasoning = if hidden {
                    ""
                } else {
                    message.reasoning.as_deref().unwrap_or("").trim()
                };
                prompt.push_str("<|im_start|>assistant\n<think>");
                prompt.push_str(reasoning);
                prompt.push_str("</think>");
                prompt.push_str(message.content.trim());
                render_tool_calls(&mut prompt, &message.tool_calls);
                prompt.push_str("<|im_end|>\n");
            }
            Role::Tool => {
                prompt.push_str("<|im_start|>tool\n");
                prompt.push_str(&message.content);
                prompt.push_str("\n<|im_end|>\n");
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
        if effort == ReasoningEffort::Off {
            prompt.push_str("</think>");
        }
    }
    Ok(prompt)
}
