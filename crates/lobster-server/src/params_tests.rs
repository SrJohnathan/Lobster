use serde_json::json;

use super::*;
use lobster_llm_runtime::Role;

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
