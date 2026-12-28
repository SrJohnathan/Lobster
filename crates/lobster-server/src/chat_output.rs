//! Parser da saída textual do Qwen4: bloco `<think>` e `<tool_call>`.

use std::collections::BTreeMap;

use serde_json::{Value, json};

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Saída do assistente separada em raciocínio, conteúdo e tool calls.
pub(crate) struct ParsedOutput {
    pub(crate) reasoning: Option<String>,
    pub(crate) content: String,
    pub(crate) tool_calls: Vec<Value>,
}

/// Pedaço de saída incremental do assistente.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum DeltaPiece {
    /// Texto de raciocínio (`reasoning_content`).
    Reasoning(String),
    /// Texto de resposta (`content`).
    Content(String),
    /// Chamada de ferramenta completa.
    ToolCall(Value),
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

/// Separa raciocínio, `<tool_call>` e texto da resposta completa.
///
/// `thinking_open` indica que o prompt terminou com `<think>` (o modelo começa
/// pelo raciocínio e fecha com `</think>`).
pub(crate) fn parse(text: &str, thinking_open: bool) -> ParsedOutput {
    let trimmed = text.trim_start();
    let (reasoning, body) = if let Some(rest) = trimmed.strip_prefix(OPEN) {
        match rest.find(CLOSE) {
            Some(index) => (
                Some(rest[..index].trim().to_owned()),
                &rest[index + CLOSE.len()..],
            ),
            None => (Some(rest.trim().to_owned()), ""),
        }
    } else if thinking_open {
        match text.find(CLOSE) {
            Some(index) => (
                Some(text[..index].trim().to_owned()),
                &text[index + CLOSE.len()..],
            ),
            None => (Some(text.trim().to_owned()), ""),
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

/// Separa incrementalmente raciocínio e conteúdo em streaming.
pub(crate) struct ThinkStream {
    thinking_open: bool,
    buffer: String,
    content: bool,
    started: bool,
    tool_count: usize,
}

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

impl ThinkStream {
    /// Cria o separador; `thinking_open` é o estado do prompt de geração.
    pub(crate) fn new(thinking_open: bool) -> Self {
        Self {
            thinking_open,
            buffer: String::new(),
            content: false,
            started: false,
            tool_count: 0,
        }
    }

    // Segura o sufixo que pode ser o começo de `tag`.
    fn hold_tag_suffix(buffer: &str, tag: &str) -> usize {
        let max = tag.len().min(buffer.len());
        (1..=max)
            .rev()
            .find(|&len| buffer.ends_with(&tag[..len]))
            .unwrap_or(0)
    }

    // Processa o buffer no estado de conteúdo, separando `<tool_call>`.
    fn push_content(&mut self, pieces: &mut Vec<DeltaPiece>) {
        loop {
            if self.buffer.is_empty() {
                break;
            }
            if let Some(start) = self.buffer.find(TOOL_OPEN) {
                if start > 0 {
                    pieces.push(DeltaPiece::Content(self.buffer[..start].to_owned()));
                    self.buffer.drain(..start);
                    continue;
                }
                let Some(end) = self.buffer.find(TOOL_CLOSE) else {
                    break;
                };
                let block = self.buffer[..end + TOOL_CLOSE.len()].to_owned();
                self.buffer.drain(..end + TOOL_CLOSE.len());
                if let Some(call) = parse_tool_call(&block, self.tool_count) {
                    self.tool_count += 1;
                    pieces.push(DeltaPiece::ToolCall(call));
                } else {
                    pieces.push(DeltaPiece::Content(block));
                }
                continue;
            }
            let hold = Self::hold_tag_suffix(&self.buffer, TOOL_OPEN);
            let emit = self.buffer.len() - hold;
            if emit > 0 {
                pieces.push(DeltaPiece::Content(self.buffer[..emit].to_owned()));
                self.buffer.drain(..emit);
            }
            break;
        }
    }

    /// Processa um pedaço de texto e devolve os pedaços já classificados.
    pub(crate) fn push(&mut self, delta: &str) -> Vec<DeltaPiece> {
        self.buffer.push_str(delta);
        let mut pieces = Vec::new();
        loop {
            if self.content {
                self.push_content(&mut pieces);
                break;
            }
            if !self.thinking_open && !self.started {
                if self.buffer.is_empty() {
                    break;
                }
                if let Some(rest) = self.buffer.strip_prefix(OPEN) {
                    let rest = rest.to_owned();
                    self.buffer = rest;
                    self.thinking_open = true;
                    self.started = true;
                    continue;
                }
                if OPEN.starts_with(&self.buffer) {
                    break;
                }
                self.content = true;
                continue;
            }
            if !self.content && self.buffer.starts_with(OPEN) && self.thinking_open {
                self.buffer.drain(..OPEN.len());
            }
            self.started = true;
            if let Some(index) = self.buffer.find(CLOSE) {
                if index > 0 {
                    pieces.push(DeltaPiece::Reasoning(self.buffer[..index].to_owned()));
                }
                self.buffer.drain(..index + CLOSE.len());
                self.content = true;
                continue;
            }
            let hold = Self::hold_tag_suffix(&self.buffer, CLOSE);
            let emit = self.buffer.len() - hold;
            if emit > 0 {
                pieces.push(DeltaPiece::Reasoning(self.buffer[..emit].to_owned()));
                self.buffer.drain(..emit);
            }
            break;
        }
        pieces
    }

    /// Finaliza e devolve o que sobrou no buffer.
    pub(crate) fn finish(&mut self) -> Vec<DeltaPiece> {
        if self.buffer.is_empty() {
            return Vec::new();
        }
        if self.content {
            let mut pieces = Vec::new();
            self.push_content(&mut pieces);
            if !self.buffer.is_empty() {
                pieces.push(DeltaPiece::Content(std::mem::take(&mut self.buffer)));
            }
            return pieces;
        }
        let text = std::mem::take(&mut self.buffer);
        if !self.thinking_open {
            vec![DeltaPiece::Content(text)]
        } else {
            vec![DeltaPiece::Reasoning(text)]
        }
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
        let parsed = parse(text, true);
        assert_eq!(parsed.reasoning.as_deref(), Some("pensando\nmais"));
        assert_eq!(parsed.content, "Vou somar.");
        assert_eq!(parsed.tool_calls.len(), 1);
        let call = &parsed.tool_calls[0];
        assert_eq!(call["function"]["name"], "soma");
        assert_eq!(call["function"]["arguments"], "{\"a\":1,\"b\":\"texto\"}");
    }

    #[test]
    fn raciocinio_sem_tag_de_abertura_quando_prompt_abriu() {
        let parsed = parse("penso</think>resposta", true);
        assert_eq!(parsed.reasoning.as_deref(), Some("penso"));
        assert_eq!(parsed.content, "resposta");
        let truncated = parse("só pensando", true);
        assert_eq!(truncated.reasoning.as_deref(), Some("só pensando"));
        assert!(truncated.content.is_empty());
    }

    #[test]
    fn texto_sem_tags_fica_intacto() {
        let parsed = parse("  Olá mundo  ", false);
        assert!(parsed.reasoning.is_none());
        assert_eq!(parsed.content, "Olá mundo");
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn stream_separa_tag_cortada_entre_deltas() {
        let mut stream = ThinkStream::new(true);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for delta in ["pens", "ando</thi", "nk>Olá", " mundo"] {
            for piece in stream.push(delta) {
                match piece {
                    DeltaPiece::Reasoning(text) => reasoning.push_str(&text),
                    DeltaPiece::Content(text) => content.push_str(&text),
                    DeltaPiece::ToolCall(call) => calls.push(call),
                }
            }
        }
        for piece in stream.finish() {
            match piece {
                DeltaPiece::Reasoning(text) => reasoning.push_str(&text),
                DeltaPiece::Content(text) => content.push_str(&text),
                DeltaPiece::ToolCall(call) => calls.push(call),
            }
        }
        assert_eq!(reasoning, "pensando");
        assert_eq!(content, "Olá mundo");
        assert!(calls.is_empty());

        let mut stream = ThinkStream::new(false);
        let mut pieces = Vec::new();
        for delta in [
            "Vou chamar <tool_",
            "call>\n<function=soma>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
        ] {
            pieces.extend(stream.push(delta));
        }
        assert!(
            pieces
                .iter()
                .any(|piece| matches!(piece, DeltaPiece::Content(text) if text == "Vou chamar "))
        );
        assert!(pieces
            .iter()
            .any(|piece| matches!(piece, DeltaPiece::ToolCall(call) if call["function"]["name"] == "soma")));
    }
}
