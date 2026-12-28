use super::*;

#[test]
fn renderiza_turnos_gemma4() {
    let template = ChatTemplate::from_jinja("<|turn> <turn|>", "").unwrap();
    assert_eq!(template, ChatTemplate::Gemma4);
    let messages = [ChatMessage::user("Olá"), ChatMessage::assistant("Oi")];
    assert_eq!(
        template.render(&messages, true).unwrap(),
        "<|turn>user\nOlá<turn|>\n<|turn>model\nOi<turn|>\n<|turn>model\n"
    );
}

#[test]
fn renderiza_role_tags_com_eos_e_prompt_de_geracao() {
    let template = ChatTemplate::from_jinja(
        "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system|>\\n' + message['content'] + eos_token }}{% elif message['role'] == 'user' %}{{ '<|user|>\\n' + message['content'] + eos_token }}{% elif message['role'] == 'assistant' %}{{ '<|assistant|>\\n' + message['content'] + eos_token }}{% endif %}{% if loop.last and add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}{% endfor %}",
        "</s>",
    )
    .expect("template role tags");
    assert_eq!(
        template,
        ChatTemplate::RoleTags {
            eos_token: "</s>".to_owned()
        }
    );
    let messages = [
        ChatMessage::system("Você é útil"),
        ChatMessage::user("Olá"),
        ChatMessage::assistant("Oi!"),
        ChatMessage::user("Tudo bem?"),
    ];
    let prompt = template.render(&messages, true).expect("render");
    assert_eq!(
        prompt,
        "<|system|>\nVocê é útil</s><|user|>\nOlá</s><|assistant|>\nOi!</s><|user|>\nTudo bem?</s><|assistant|>"
    );
    let no_gen = template
        .render(&messages, false)
        .expect("render sem geração");
    assert!(no_gen.ends_with("Tudo bem?</s>"));
    assert!(!no_gen.ends_with("<|assistant|>"));
    assert_eq!(no_gen.matches("<|assistant|>").count(), 1);
}

#[test]
fn renderiza_chatml() {
    let template = ChatTemplate::from_jinja(
        "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}",
        "",
    )
    .expect("template chatml");
    assert_eq!(template, ChatTemplate::ChatMl);
    let messages = [
        ChatMessage::system("Sistema"),
        ChatMessage::user("Pergunta"),
    ];
    assert_eq!(
        template.render(&messages, true).expect("render"),
        "<|im_start|>system\nSistema<|im_end|>\n<|im_start|>user\nPergunta<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        template
            .render(&messages, false)
            .expect("render sem geração"),
        "<|im_start|>system\nSistema<|im_end|>\n<|im_start|>user\nPergunta<|im_end|>\n"
    );
}

#[test]
fn renderiza_qwen4_texto_com_bloco_de_raciocinio() {
    let jinja = "{% set effort = reasoning_effort | default('high') %}{{ '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' + '<|im_end|>\\n' }}{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{{ '<think>' }}{% endif %}";
    let template = ChatTemplate::from_jinja(jinja, "").expect("template Qwen4");
    assert_eq!(template, ChatTemplate::Qwen4);
    let messages = [
        ChatMessage::system("Sistema"),
        ChatMessage::user("Pergunta"),
        ChatMessage::assistant("  Resposta  "),
    ];
    assert_eq!(
        template.render(&messages, true).expect("render"),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
         <|im_start|>system\nSistema<|im_end|>\n\
         <|im_start|>user\nPergunta<|im_end|>\n\
         <|im_start|>assistant\n<think></think>Resposta<|im_end|>\n\
         <|im_start|>assistant\n<think>"
    );
    assert_eq!(
        template
            .render(&messages, false)
            .expect("render sem geração"),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
         <|im_start|>system\nSistema<|im_end|>\n\
         <|im_start|>user\nPergunta<|im_end|>\n\
         <|im_start|>assistant\n<think></think>Resposta<|im_end|>\n"
    );
}

#[test]
fn rejeita_template_desconhecido_e_mensagens_vazias() {
    assert!(matches!(
        ChatTemplate::from_jinja("{{ messages }}", ""),
        Err(RuntimeError::UnsupportedChatTemplate)
    ));
    let template = ChatTemplate::ChatMl;
    assert!(matches!(
        template.render(&[], true),
        Err(RuntimeError::InvalidChat(_))
    ));
}
