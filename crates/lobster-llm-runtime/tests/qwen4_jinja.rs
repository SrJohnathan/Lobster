//! Validação opt-in do motor Jinja com o template real do Qwen4.
//!
//! Requer `LOBSTER_QWEN4_SHARD1`; execute com
//! `LOBSTER_QWEN4_SHARD1=<shard1> cargo test --release -p lobster-llm-runtime --test qwen4_jinja -- --ignored --nocapture`.
//! Compara o template Jinja real com o renderizador em texto puro
//! (`ChatTemplate::Qwen4`) nos casos cobertos por ele e testa ordenação de
//! resultados de ferramenta, que só o Jinja faz.

use std::path::PathBuf;

use lobster_llm_gguf::GgufSet;
use lobster_llm_runtime::{
    ChatMessage, ChatRenderOptions, ChatTemplate, ReasoningEffort, ToolCall, ToolDefinition,
    render_jinja,
};

fn shard1_path() -> PathBuf {
    std::env::var_os("LOBSTER_QWEN4_SHARD1")
        .map(PathBuf::from)
        .expect("defina LOBSTER_QWEN4_SHARD1 com o primeiro shard")
}

fn template_text() -> String {
    let set = GgufSet::open(shard1_path()).expect("abrir shards");
    set.primary()
        .metadata()
        .get_str("tokenizer.chat_template")
        .expect("tokenizer.chat_template no GGUF")
        .to_owned()
}

fn tools() -> Vec<ToolDefinition> {
    vec![ToolDefinition {
        name: "soma".to_owned(),
        description: "Soma dois números".to_owned(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}}
        }),
    }]
}

// Compara duas renderizações; no bloco <tools> o JSON pode diferir em espaços
// e ordem de chaves (o Jinja preserva a ordem de inserção e usa o formato
// padrão do Python; o renderizador manual usa JSON compacto ordenado).
fn split_tools(text: &str) -> Option<(&str, String, &str)> {
    let start = text.find("<tools>\n")? + "<tools>\n".len();
    let end = text[start..].find("\n</tools>")? + start;
    Some((&text[..start], text[start..end].to_owned(), &text[end..]))
}

fn assert_rendered_equal(label: &str, actual: &str, expected: &str) {
    match (split_tools(actual), split_tools(expected)) {
        (Some((prefix_a, json_a, suffix_a)), Some((prefix_e, json_e, suffix_e))) => {
            assert_eq!(prefix_a, prefix_e, "{label}: prefixo das tools divergiu");
            assert_eq!(suffix_a, suffix_e, "{label}: sufixo das tools divergiu");
            let value_a: serde_json::Value = serde_json::from_str(&json_a)
                .unwrap_or_else(|err| panic!("{label}: JSON das tools inválido: {err}"));
            let value_e: serde_json::Value = serde_json::from_str(&json_e)
                .unwrap_or_else(|err| panic!("{label}: JSON manual inválido: {err}"));
            assert_eq!(value_a, value_e, "{label}: JSON das tools divergiu");
        }
        (None, None) => assert_eq!(actual, expected, "{label} divergiu"),
        _ => panic!("{label}: só um dos lados tem bloco de tools"),
    }
}

fn call(id: &str, name: &str, arguments: Vec<(&str, serde_json::Value)>) -> ToolCall {
    ToolCall {
        id: Some(id.to_owned()),
        name: name.to_owned(),
        arguments: arguments
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    }
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1)"]
fn template_qwen4_real_bate_com_renderizador_em_texto() {
    let template = template_text();
    let manual = ChatTemplate::Qwen4;
    let base_messages = [
        ChatMessage::system("Sistema"),
        ChatMessage::user("Pergunta"),
        ChatMessage::assistant("Resposta").with_reasoning("  pensando  "),
        ChatMessage::user("Outra"),
    ];
    let scenarios: Vec<(&str, Vec<ChatMessage>, ChatRenderOptions)> = vec![
        (
            "texto simples",
            base_messages.to_vec(),
            ChatRenderOptions::default(),
        ),
        (
            "esforço baixo",
            base_messages.to_vec(),
            ChatRenderOptions {
                reasoning_effort: Some(ReasoningEffort::Low),
                ..ChatRenderOptions::default()
            },
        ),
        (
            "thinking desligado",
            base_messages.to_vec(),
            ChatRenderOptions {
                enable_thinking: Some(false),
                ..ChatRenderOptions::default()
            },
        ),
        (
            "sem preservar thinking",
            base_messages.to_vec(),
            ChatRenderOptions {
                preserve_thinking: false,
                ..ChatRenderOptions::default()
            },
        ),
        (
            "tools e chamadas",
            vec![
                ChatMessage::user("Quanto é 1+2?").with_reasoning("ignorado"),
                ChatMessage::assistant("Vou somar.").with_reasoning("pensando"),
                ChatMessage::assistant("").with_tool_calls(vec![call(
                    "c1",
                    "soma",
                    vec![("a", serde_json::json!(1)), ("b", serde_json::json!(2))],
                )]),
                ChatMessage::tool("c1", "3"),
            ],
            ChatRenderOptions {
                tools: tools(),
                ..ChatRenderOptions::default()
            },
        ),
        (
            "tools com esforço xhigh",
            vec![ChatMessage::user("Oi")],
            ChatRenderOptions {
                tools: tools(),
                reasoning_effort: Some(ReasoningEffort::XHigh),
                ..ChatRenderOptions::default()
            },
        ),
    ];
    for (label, messages, options) in &scenarios {
        for add_generation_prompt in [true, false] {
            let expected = manual
                .render_with_options(messages, add_generation_prompt, options)
                .unwrap_or_else(|err| panic!("{label}: manual falhou: {err}"));
            let actual = render_jinja(&template, messages, add_generation_prompt, options)
                .unwrap_or_else(|err| panic!("{label}: jinja falhou: {err}"));
            assert_rendered_equal(
                &format!("{label} (generation={add_generation_prompt})"),
                &actual,
                &expected,
            );
        }
    }
    // Conflito de opções também é rejeitado pelo raise_exception do template.
    let conflict = ChatRenderOptions {
        reasoning_effort: Some(ReasoningEffort::High),
        enable_thinking: Some(false),
        ..ChatRenderOptions::default()
    };
    assert!(
        render_jinja(&template, &base_messages, true, &conflict).is_err(),
        "conflito deveria falhar no template"
    );
}

#[test]
#[ignore = "requer os shards reais (LOBSTER_QWEN4_SHARD1)"]
fn jinja_ordena_resultados_de_tool_por_chamada() {
    let template = template_text();
    let messages = [
        ChatMessage::assistant("").with_tool_calls(vec![
            call("c1", "soma", vec![("a", serde_json::json!(1))]),
            call("c2", "soma", vec![("a", serde_json::json!(2))]),
        ]),
        ChatMessage::tool("c2", "resultado-2"),
        ChatMessage::tool("c1", "resultado-1"),
    ];
    let rendered = render_jinja(&template, &messages, false, &ChatRenderOptions::default())
        .expect("render Jinja");
    let first = rendered.find("resultado-1").expect("resultado-1");
    let second = rendered.find("resultado-2").expect("resultado-2");
    assert!(
        first < second,
        "resultados deveriam sair na ordem das chamadas c1, c2:\n{rendered}"
    );
}
