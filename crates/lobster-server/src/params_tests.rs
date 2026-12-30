use serde_json::json;

use super::*;
use lobster_llm_runtime::{ReasoningEffort, Role};

#[test]
fn valida_requisicao_de_chat_com_extensoes() {
    let value = json!({
        "model": "tiny",
        "messages": [
            {"role": "system", "content": "Você é útil"},
            {"role": "developer", "content": "Extra"},
            {"role": "user", "content": "Oi"},
            {"role": "assistant", "content": "Olá"}
        ],
        "max_completion_tokens": 12,
        "stream": true,
        "temperature": 0.5,
        "top_p": 0.9,
        "top_k": 20,
        "min_p": 0.05,
        "repeat_penalty": 1.2,
        "frequency_penalty": 0.3,
        "presence_penalty": 0.4,
        "seed": 7,
        "stop": ["FIM", "STOP"]
    });
    let request = parse_chat_request(&value).expect("requisição válida");
    assert_eq!(request.messages.len(), 4);
    assert_eq!(request.messages[0].role, Role::System);
    assert_eq!(request.messages[1].role, Role::System);
    assert_eq!(request.messages[2].role, Role::User);
    assert_eq!(request.messages[3].role, Role::Assistant);
    assert_eq!(request.max_tokens, 12);
    assert!(request.stream);
    assert_eq!(request.sampling.temperature, 0.5);
    assert_eq!(request.sampling.top_p, 0.9);
    assert_eq!(request.sampling.top_k, 20);
    assert_eq!(request.sampling.min_p, 0.05);
    assert_eq!(request.sampling.repetition_penalty, 1.2);
    assert_eq!(request.sampling.frequency_penalty, 0.3);
    assert_eq!(request.sampling.presence_penalty, 0.4);
    assert_eq!(request.sampling.seed, 7);
    assert_eq!(request.stop, vec!["FIM", "STOP"]);
}

#[test]
fn valida_tools_e_raciocinio_do_chat() {
    let request = parse_chat_request(&json!({
        "messages": [
            {"role": "user", "content": "Oi"},
            {"role": "assistant", "content": "", "reasoning_content": "penso",
             "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "soma", "arguments": "{\"a\": 1}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "1"}
        ],
        "tools": [{"type": "function", "function": {
            "name": "soma", "description": "Soma", "parameters": {"type": "object"}
        }}],
        "reasoning_effort": "low",
        "enable_thinking": true,
        "preserve_thinking": false
    }))
    .expect("chat com tools");
    assert_eq!(request.messages.len(), 3);
    assert_eq!(request.messages[2].role, Role::Tool);
    assert_eq!(request.messages[1].reasoning.as_deref(), Some("penso"));
    assert_eq!(request.messages[1].tool_calls[0].name, "soma");
    assert_eq!(request.render.tools.len(), 1);
    assert_eq!(request.render.reasoning_effort, Some(ReasoningEffort::Low));
    assert_eq!(request.render.enable_thinking, Some(true));
    assert!(!request.render.preserve_thinking);
    assert!(
        parse_chat_request(&json!({
            "messages": [{"role": "user", "content": "Oi"}],
            "reasoning_effort": "extremo"
        }))
        .is_err()
    );
}

#[test]
fn valida_logprobs_e_top_logprobs() {
    let chat = parse_chat_request(&json!({
        "messages": [{"role": "user", "content": "Oi"}],
        "logprobs": true,
        "top_logprobs": 5
    }))
    .expect("chat com logprobs");
    assert!(chat.logprobs);
    assert_eq!(chat.top_logprobs, 5);
    let completion = parse_completion_request(&json!({"prompt": "Oi", "logprobs": 3}))
        .expect("completion com contagem");
    assert!(completion.logprobs);
    assert_eq!(completion.top_logprobs, 3);
    for invalid in [
        json!({"messages": [{"role": "user", "content": "Oi"}], "top_logprobs": 2}),
        json!({"messages": [{"role": "user", "content": "Oi"}], "logprobs": true, "top_logprobs": 21}),
        json!({"prompt": "Oi", "logprobs": 21}),
        json!({"prompt": "Oi", "logprobs": "sim"}),
    ] {
        let result = if invalid.get("messages").is_some() {
            parse_chat_request(&invalid).map(|_| ())
        } else {
            parse_completion_request(&invalid).map(|_| ())
        };
        assert!(matches!(result, Err(ApiError::BadRequest(_))));
    }
}

#[test]
fn padroes_e_erros_de_chat() {
    let value = json!({"messages": [{"role": "user", "content": "Oi"}]});
    let request = parse_chat_request(&value).expect("padrões");
    assert_eq!(request.max_tokens, 64);
    assert!(!request.stream);
    assert_eq!(request.sampling, SamplingParams::default());

    let invalid = [
        json!({}),
        json!({"messages": []}),
        json!({"messages": [{"role": "user"}]}),
        json!({"messages": [{"role": "user", "content": 1}]}),
        json!({"messages": [{"role": "outro", "content": "x"}]}),
        json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": -1}),
        json!({"messages": [{"role": "user", "content": "x"}], "temperature": -1.0}),
        json!({"messages": [{"role": "user", "content": "x"}], "top_p": 0.0}),
        json!({"messages": [{"role": "user", "content": "x"}], "seed": -1}),
        json!({"messages": [{"role": "user", "content": "x"}], "stop": [1]}),
        json!({"messages": [{"role": "user", "content": "x"}], "stop": ["a", "b", "c", "d", "e"]}),
    ];
    for item in invalid {
        assert!(
            matches!(parse_chat_request(&item), Err(ApiError::BadRequest(_))),
            "deveria rejeitar {item}"
        );
    }
}

#[test]
fn valida_conteudo_multimodal_com_data_url() {
    let request = parse_chat_request(&json!({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Descreva "},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            {"type": "text", "text": "a imagem."}
        ]}]
    }))
    .expect("chat multimodal");
    assert_eq!(request.messages[0].content, "Descreva <image>a imagem.");
    assert_eq!(request.image.as_deref(), Some(&b"\x89PNG\r\n\x1a\n"[..]));

    let errors = [
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://exemplo.com/a.png"}}
        ]}]}),
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/gif;base64,iVBORw0KGgo="}}
        ]}]}),
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        ]}]}),
        json!({"messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
            ]},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
            ]}
        ]}),
        json!({"messages": [{"role": "user", "content": [
            {"type": "audio", "audio": "x"}
        ]}]}),
        json!({"messages": [{"role": "assistant", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        ]}]}),
    ];
    for item in errors {
        assert!(
            matches!(parse_chat_request(&item), Err(ApiError::BadRequest(_))),
            "deveria rejeitar {item}"
        );
    }
}

#[test]
fn valida_requisicao_de_completion() {
    let value = json!({"prompt": "Olá", "max_tokens": 5, "temperature": 0});
    let request = parse_completion_request(&value).expect("válida");
    assert_eq!(request.prompt, "Olá");
    assert_eq!(request.max_tokens, 5);
    assert_eq!(request.sampling.temperature, 0.0);
    assert!(!request.stream);

    assert!(matches!(
        parse_completion_request(&json!({})),
        Err(ApiError::BadRequest(_))
    ));
    assert!(matches!(
        parse_completion_request(&json!({"prompt": ""})),
        Err(ApiError::BadRequest(_))
    ));
}
