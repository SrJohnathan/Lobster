//! Testes do motor Jinja de templates de conversa.

use super::render_jinja;
use crate::chat::{ChatMessage, ChatRenderOptions, ReasoningEffort, ToolCall, ToolDefinition};

fn simple_template() -> String {
    concat!(
        "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>",
        "{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    .to_owned()
}

#[test]
fn renderiza_mensagens_e_prompt_de_geracao() {
    let messages = vec![ChatMessage::system("seja breve"), ChatMessage::user("olá")];
    let out = render_jinja(
        &simple_template(),
        &messages,
        true,
        &ChatRenderOptions::default(),
    )
    .expect("render");
    assert_eq!(
        out,
        "<system>seja breve</system><user>olá</user><assistant>"
    );
    let out = render_jinja(
        &simple_template(),
        &messages,
        false,
        &ChatRenderOptions::default(),
    )
    .expect("render");
    assert!(!out.ends_with("<assistant>"));
}

#[test]
fn remove_tags_de_geracao_e_mantem_comentarios() {
    let template = "{#- comentário -#}{%- generation -%}ok{%- endgeneration -%}";
    let out = render_jinja(
        template,
        &[ChatMessage::user("x")],
        false,
        &ChatRenderOptions::default(),
    )
    .expect("render");
    assert_eq!(out, "ok");
}

#[test]
fn tools_e_parametros_de_raciocinio_chegam_ao_template() {
    let template = concat!(
        "{{ messages[0].content }}|{{ tools | length }}|",
        "{{ enable_thinking }}|{{ reasoning_effort }}|{{ preserve_thinking }}|",
        "{% for tool in tools %}{{ tool.function.name }}{% endfor %}"
    );
    let options = ChatRenderOptions {
        reasoning_effort: Some(ReasoningEffort::Low),
        enable_thinking: Some(false),
        preserve_thinking: false,
        tools: vec![ToolDefinition {
            name: "somar".to_owned(),
            description: "soma".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
        }],
    };
    let out = render_jinja(template, &[ChatMessage::user("oi")], false, &options).expect("render");
    assert_eq!(out, "oi|1|False|low|False|somar");
}

#[test]
fn mensagem_com_tool_calls_e_resultado() {
    let template = concat!(
        "{% for m in messages %}",
        "{% if m.tool_calls %}{% for c in m.tool_calls %}",
        "{{ c.function.name }}({% for k, v in c.function.arguments | items %}{{ k }}={{ v }};{% endfor %})",
        "{% endfor %}{% endif %}",
        "{% if m.get('tool_call_id') %}[{{ m.get('tool_call_id') }}]{% endif %}",
        "{% endfor %}"
    );
    let assistant = ChatMessage::assistant("").with_tool_calls(vec![ToolCall {
        id: Some("call_1".to_owned()),
        name: "somar".to_owned(),
        arguments: vec![
            ("b".to_owned(), serde_json::json!(2)),
            ("a".to_owned(), serde_json::json!(1)),
        ],
    }]);
    let tool = ChatMessage::tool("call_1", "3");
    let out = render_jinja(
        template,
        &[assistant, tool],
        false,
        &ChatRenderOptions::default(),
    )
    .expect("render");
    assert_eq!(out, "somar(b=2;a=1;)[call_1]");
}

#[test]
fn raise_exception_e_template_invalido_geram_erro() {
    let messages = [ChatMessage::user("x")];
    let options = ChatRenderOptions::default();
    assert!(render_jinja("{{ raise_exception('boom') }}", &messages, false, &options).is_err());
    assert!(render_jinja("{% if %}", &messages, false, &options).is_err());
    assert!(render_jinja(&simple_template(), &[], false, &options).is_err());
}
