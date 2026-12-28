//! Parser da saída textual do Qwen4: bloco `<think>` e `<tool_call>`.

use std::collections::BTreeMap;

use serde_json::{Value, json};

/// Saída do assistente separada em raciocínio, conteúdo e tool calls.
pub(crate) struct ParsedOutput {
    pub(crate) reasoning: Option<String>,
    pub(crate) content: String,
    pub(crate) tool_calls: Vec<Value>,
}

// Lê o valor de um parâmetro: tenta JSON e cai em string.
fn parse_value(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned()))
}

// Extrai uma chamada de `<tool_call>...</tool_call>`.
fn parse_tool_call(block: &str, index: usize) -> Option<Value> {
    let rest = block.strip_prefix("<tool_call>")?;
    let rest = rest.trim_start();
    let rest = rest.strip_prefix("<function=")?;
    let (name, mut cursor) = rest.split_once('>')?;
    let mut arguments = BTreeMap::new();
    while let Some(start) = cursor.find("<parameter=") {
        let after = &cursor[start + "<parameter=".len()..];
        let (key, after) = after.split_once('>')?;
        let after = after.strip_prefix('\n').unwrap_or(after);
        let (value, next) = after.split_once('\n')?;
        if !next.starts_with("</parameter>") {
            // Valor com quebras internas: procura o fechamento do parâmetro.
            let end = next.find("\n</parameter>")?;
            let full = format!("{value}\n{}", &next[..end]);
            arguments.insert(key.trim().to_owned(), parse_value(&full));
            cursor = &next[end + "\n</parameter>".len()..];
        } else {
            arguments.insert(key.trim().to_owned(), parse_value(value));
            cursor = &next["</parameter>".len()..];
        }
    }
    let arguments = Value::Object(arguments.into_iter().collect());
    Some(json!({
        "id": format!("call_{index}"),
        "type": "function",
        "function": {
            "name": name.trim(),
            "arguments": arguments.to_string(),
        }
    }))
}

/// Separa `<think>`, `<tool_call>` e o texto restante da resposta.
pub(crate) fn parse(text: &str) -> ParsedOutput {
    let trimmed = text.trim_start();
    let (reasoning, body) = if let Some(rest) = trimmed.strip_prefix("<think>") {
        match rest.find("</think>") {
            Some(index) => (
                Some(rest[..index].trim().to_owned()),
                &rest[index + "</think>".len()..],
            ),
            None => (Some(rest.trim().to_owned()), ""),
        }
    } else {
        (None, text)
    };
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut cursor = body;
    while let Some(start) = cursor.find("<tool_call>") {
        content.push_str(&cursor[..start]);
        let after = &cursor[start..];
        let Some(end) = after.find("</tool_call>") else {
            // Bloco incompleto (geração cortada): mantém como texto.
            content.push_str(after);
            cursor = "";
            break;
        };
        let block = &after[..end + "</tool_call>".len()];
        if let Some(call) = parse_tool_call(block, tool_calls.len()) {
            tool_calls.push(call);
        } else {
            content.push_str(block);
        }
        cursor = &after[end + "</tool_call>".len()..];
    }
    content.push_str(cursor);
    ParsedOutput {
        reasoning: reasoning.filter(|value| !value.is_empty()),
        content: content.trim().to_owned(),
        tool_calls,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separa_raciocinio_e_tool_call() {
        let text = "<think>pensando\nmais</think>Vou somar.\
                    <tool_call>\n<function=soma>\n<parameter=a>\n1\n</parameter>\
                    \n<parameter=b>\ntexto\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse(text);
        assert_eq!(parsed.reasoning.as_deref(), Some("pensando\nmais"));
        assert_eq!(parsed.content, "Vou somar.");
        assert_eq!(parsed.tool_calls.len(), 1);
        let call = &parsed.tool_calls[0];
        assert_eq!(call["function"]["name"], "soma");
        assert_eq!(call["function"]["arguments"], "{\"a\":1,\"b\":\"texto\"}");
    }

    #[test]
    fn texto_sem_tags_fica_intacto() {
        let parsed = parse("  Olá mundo  ");
        assert!(parsed.reasoning.is_none());
        assert_eq!(parsed.content, "Olá mundo");
        assert!(parsed.tool_calls.is_empty());
    }
}
