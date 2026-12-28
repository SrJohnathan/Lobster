//! Renderização de templates de conversa Jinja arbitrários.
//!
//! O motor é o `minijinja` (Rust puro). O template vem de
//! `tokenizer.chat_template` no GGUF e recebe as mesmas variáveis que o
//! `llama.cpp` e o Hugging Face passam: `messages`, `tools`,
//! `add_generation_prompt`, `enable_thinking`, `reasoning_effort` e
//! `preserve_thinking`. As tags `{% generation %}`/`{% endgeneration %}` do
//! Hugging Face (usadas só para máscara de treino) são removidas antes de
//! compilar, porque não alteram o texto renderizado.

use std::sync::Arc;

use minijinja::value::{Enumerator, Object, ObjectRepr};
use minijinja::{Environment, Error as JinjaError, ErrorKind, State, Value};
use serde_json::Value as Json;

use crate::chat::{ChatMessage, ChatRenderOptions, Role};
use crate::error::RuntimeError;

/// Renderiza `messages` com o texto de template Jinja do modelo.
///
/// `template` é o conteúdo de `tokenizer.chat_template`; `messages` não pode
/// ser vazio. Erros: template inválido ou `raise_exception` disparado pelo
/// próprio template viram [`RuntimeError::InvalidChat`].
///
/// # Errors
///
/// Retorna [`RuntimeError::InvalidChat`] para lista vazia, template que não
/// compila ou erro de execução do template.
pub fn render_jinja(
    template: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    options: &ChatRenderOptions,
) -> Result<String, RuntimeError> {
    if messages.is_empty() {
        return Err(RuntimeError::InvalidChat("lista de mensagens vazia"));
    }
    let source = strip_generation_tags(template);
    let mut env = Environment::new();
    env.add_function("raise_exception", raise_exception);
    env.add_template("chat", &source)
        .map_err(|_| RuntimeError::InvalidChat("template Jinja inválido"))?;
    let value = build_context(messages, add_generation_prompt, options);
    let template = env
        .get_template("chat")
        .map_err(|_| RuntimeError::InvalidChat("template Jinja inválido"))?;
    template
        .render(value)
        .map_err(|_| RuntimeError::InvalidChat("falha ao renderizar template Jinja"))
}

/// Indica se o texto de template compila como Jinja.
///
/// Usado na detecção do template para rejeitar arquivos com template
/// sintaticamente inválido sem tentar renderizar.
pub(crate) fn compiles(template: &str) -> bool {
    let source = strip_generation_tags(template);
    let mut env = Environment::new();
    env.add_template("chat", &source).is_ok() && env.get_template("chat").is_ok()
}

// Função `raise_exception` do Hugging Face: interrompe a renderização.
fn raise_exception(message: String) -> Result<Value, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, message))
}

// Remove tags `{% generation %}`/`{% endgeneration %}` (e variantes com `-`),
// que só marcam trechos para máscara de tokens no treinamento.
fn strip_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        out.push_str(&rest[..start]);
        let Some(end_rel) = rest[start + 2..].find("%}") else {
            out.push_str(&rest[start..]);
            return out;
        };
        let end = start + 2 + end_rel + 2;
        let inner = rest[start + 2..end - 2]
            .trim()
            .trim_start_matches('-')
            .trim_end_matches('-')
            .trim();
        if inner != "generation" && inner != "endgeneration" {
            out.push_str(&rest[start..end]);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

// Dicionário ordenado exposto ao Jinja com o método `.get(chave, padrão)` do
// Python, usado pelo template Qwen4 (`message.get('role')`). O minijinja não
// oferece esse método em mapas nativos.
#[derive(Debug)]
struct PyDict(Vec<(String, Value)>);

impl PyDict {
    fn new() -> Self {
        Self(Vec::new())
    }

    // Acrescenta (ou substitui) um campo mantendo a ordem de inserção.
    fn set(&mut self, key: &str, value: Value) {
        if let Some(slot) = self.0.iter_mut().find(|(name, _)| name == key) {
            slot.1 = value;
        } else {
            self.0.push((key.to_owned(), value));
        }
    }

    fn get(&self, key: &str) -> Option<&Value> {
        self.0
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }
}

impl Object for PyDict {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get(key.as_str()?).cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(
            self.0
                .iter()
                .map(|(key, _)| Value::from(key.clone()))
                .collect(),
        )
    }

    fn is_true(self: &Arc<Self>) -> bool {
        !self.0.is_empty()
    }

    fn call_method(
        self: &Arc<Self>,
        _state: &mut State<'_, '_>,
        method: &str,
        args: &[Value],
    ) -> Result<Value, JinjaError> {
        match method {
            "get" => {
                let key = args.first().and_then(Value::as_str).ok_or_else(|| {
                    JinjaError::new(ErrorKind::InvalidOperation, "get exige chave")
                })?;
                Ok(self
                    .get(key)
                    .cloned()
                    .or_else(|| args.get(1).cloned())
                    .unwrap_or_else(|| Value::from(())))
            }
            other => Err(JinjaError::new(
                ErrorKind::UnknownMethod,
                format!("dicionário sem método {other}"),
            )),
        }
    }
}

// Valor Jinja de uma string.
fn text(value: &str) -> Value {
    Value::from(value.to_owned())
}

// Valor Jinja de uma opção de texto (`null` quando ausente).
fn optional_text(value: Option<&str>) -> Value {
    value.map_or_else(|| Value::from(()), text)
}

// Converte um valor JSON (argumentos/parâmetros) para valor Jinja.
fn json_value(value: &Json) -> Value {
    Value::from(minijinja::value::Serde(value.clone()))
}

// Converte uma mensagem no dicionário esperado pelos templates do HF.
fn message_dict(message: &ChatMessage) -> Value {
    let mut object = PyDict::new();
    object.set("role", text(role_name(message.role)));
    object.set("content", text(&message.content));
    if let Some(reasoning) = &message.reasoning {
        object.set("reasoning_content", text(reasoning));
    }
    if !message.tool_calls.is_empty() {
        let calls: Vec<Value> = message
            .tool_calls
            .iter()
            .map(|call| {
                let mut arguments = PyDict::new();
                for (name, value) in &call.arguments {
                    arguments.set(name, json_value(value));
                }
                let mut function = PyDict::new();
                function.set("name", text(&call.name));
                function.set("arguments", Value::from_object(arguments));
                let mut entry = PyDict::new();
                entry.set("id", optional_text(call.id.as_deref()));
                entry.set("type", text("function"));
                entry.set("function", Value::from_object(function));
                Value::from_object(entry)
            })
            .collect();
        object.set("tool_calls", Value::from(calls));
    }
    object.set(
        "tool_call_id",
        optional_text(message.tool_call_id.as_deref()),
    );
    Value::from_object(object)
}

// Converte as mensagens e opções no objeto de contexto do template.
fn build_context(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    options: &ChatRenderOptions,
) -> Value {
    let messages_value: Vec<Value> = messages.iter().map(message_dict).collect();
    let tools: Vec<Value> = options
        .tools
        .iter()
        .map(|tool| {
            let mut function = PyDict::new();
            function.set("name", text(&tool.name));
            function.set("description", text(&tool.description));
            function.set("parameters", json_value(&tool.parameters));
            let mut entry = PyDict::new();
            entry.set("type", text("function"));
            entry.set("function", Value::from_object(function));
            Value::from_object(entry)
        })
        .collect();
    let mut context = PyDict::new();
    context.set("messages", Value::from(messages_value));
    context.set("tools", Value::from(tools));
    context.set("add_generation_prompt", Value::from(add_generation_prompt));
    context.set(
        "enable_thinking",
        options
            .enable_thinking
            .map_or_else(|| Value::from(()), Value::from),
    );
    context.set(
        "reasoning_effort",
        optional_text(options.reasoning_effort.map(|effort| effort.as_str())),
    );
    context.set("preserve_thinking", Value::from(options.preserve_thinking));
    Value::from_object(context)
}

// Nome do papel no formato do template.
fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

#[cfg(test)]
#[path = "chat_jinja_tests.rs"]
mod tests;
