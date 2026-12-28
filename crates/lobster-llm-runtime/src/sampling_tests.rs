use super::*;

#[test]
fn greedy_escolhe_argmax_e_ignora_nao_finitos() {
    let mut sampler = Sampler::new(SamplingParams::greedy()).expect("greedy");
    let token = sampler
        .sample(&[1.0, f32::NAN, 3.0, f32::INFINITY, 3.0], &[])
        .expect("amostra");
    assert_eq!(token, 2);
    assert!(matches!(
        sampler.sample(&[f32::NAN, f32::NEG_INFINITY], &[]),
        Err(RuntimeError::InvalidSampling(_))
    ));
}

#[test]
fn logprobs_do_token_e_dos_candidatos() {
    let logits = [0.0f32, 1.0, 2.0];
    let mut sampler = Sampler::new(SamplingParams::greedy()).expect("greedy");
    let sampled = sampler
        .sample_with_logprobs(&logits, &[], 2)
        .expect("amostra com logprobs");
    assert_eq!(sampled.token, 2);
    assert_eq!(sampled.top_logprobs.len(), 2);
    assert_eq!(sampled.top_logprobs[0].0, 2);
    assert_eq!(sampled.top_logprobs[1].0, 1);
    // log_softmax de [0,1,2] em temperatura 1.
    let sum = (0.0f32).exp() + 1.0f32.exp() + 2.0f32.exp();
    let expected = 2.0 - sum.ln();
    assert!((sampled.logprob - expected).abs() < 1e-5);
    assert!((sampled.top_logprobs[0].1 - expected).abs() < 1e-5);
    let without_top = sampler
        .sample_with_logprobs(&logits, &[], 0)
        .expect("sem top");
    assert!(without_top.top_logprobs.is_empty());
    assert_eq!(without_top.logprob, sampled.logprob);
}

#[test]
fn parametros_invalidos_sao_rejeitados() {
    let invalid = [
        SamplingParams {
            temperature: -1.0,
            ..SamplingParams::default()
        },
        SamplingParams {
            top_p: 0.0,
            ..SamplingParams::default()
        },
        SamplingParams {
            min_p: 1.5,
            ..SamplingParams::default()
        },
        SamplingParams {
            repetition_penalty: 0.0,
            ..SamplingParams::default()
        },
    ];
    for params in invalid {
        assert!(matches!(
            Sampler::new(params),
            Err(RuntimeError::InvalidSampling(_))
        ));
    }
}

#[test]
fn temperatura_zero_e_top_k_um_sao_greedy() {
    let logits = [0.5f32, 2.0, 1.0];
    let mut greedy = Sampler::new(SamplingParams::greedy()).expect("greedy");
    let mut temp_zero = Sampler::new(SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    })
    .expect("temp zero");
    let mut top_k_one = Sampler::new(SamplingParams {
        top_k: 1,
        ..SamplingParams::default()
    })
    .expect("top_k 1");
    for _ in 0..20 {
        assert_eq!(greedy.sample(&logits, &[]).expect("greedy"), 1);
        assert_eq!(temp_zero.sample(&logits, &[]).expect("temp zero"), 1);
        assert_eq!(top_k_one.sample(&logits, &[]).expect("top_k 1"), 1);
    }
}

#[test]
fn top_k_e_min_p_restringem_candidatos() {
    let logits = [0.0f32, 0.0, 0.0, 0.0];
    let mut sampler = Sampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 2,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        repeat_last_n: 0,
        seed: 7,
    })
    .expect("sampler");
    for _ in 0..200 {
        assert!(sampler.sample(&logits, &[]).expect("amostra") < 2);
    }

    let mut min_p = Sampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.9,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        repeat_last_n: 0,
        seed: 7,
    })
    .expect("min_p");
    let peaked = [0.0f32, 5.0, 4.0, -5.0];
    for _ in 0..100 {
        assert_eq!(min_p.sample(&peaked, &[]).expect("amostra"), 1);
    }
}

#[test]
fn penalidade_de_repeticao_muda_a_escolha() {
    let logits = [5.0f32, 4.9];
    let mut sampler = Sampler::new(SamplingParams {
        temperature: 0.0,
        repetition_penalty: 10.0,
        repeat_last_n: 8,
        ..SamplingParams::greedy()
    })
    .expect("sampler");
    assert_eq!(sampler.sample(&logits, &[0]).expect("com penalidade"), 1);
    assert_eq!(sampler.sample(&logits, &[1]).expect("sem penalidade"), 0);
}

#[test]
fn mesma_semente_reproduz_e_sementes_diferentes_variam() {
    let logits = [1.0f32, 1.0, 1.0, 1.0];
    let params = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        repeat_last_n: 0,
        seed: 123,
    };
    let mut first = Sampler::new(params.clone()).expect("primeiro");
    let mut second = Sampler::new(params).expect("segundo");
    let first_draws: Vec<u32> = (0..32)
        .map(|_| first.sample(&logits, &[]).expect("amostra"))
        .collect();
    let second_draws: Vec<u32> = (0..32)
        .map(|_| second.sample(&logits, &[]).expect("amostra"))
        .collect();
    assert_eq!(first_draws, second_draws);
    assert!(first_draws.windows(2).any(|pair| pair[0] != pair[1]));
}

#[test]
fn penalidades_de_frequencia_e_presenca_mudam_a_escolha() {
    let logits = [5.0f32, 4.0];
    let mut frequency = Sampler::new(SamplingParams {
        temperature: 0.0,
        frequency_penalty: 1.0,
        repeat_last_n: 8,
        ..SamplingParams::greedy()
    })
    .expect("frequência");
    // Token 0 aparece 2 vezes na janela: 5 - 1*2 = 3 < 4.
    assert_eq!(frequency.sample(&logits, &[0, 0]).expect("amostra"), 1);

    let mut presence = Sampler::new(SamplingParams {
        temperature: 0.0,
        presence_penalty: 1.5,
        repeat_last_n: 8,
        ..SamplingParams::greedy()
    })
    .expect("presença");
    // Presença desconta uma vez: 5 - 1.5 = 3.5 < 4.
    assert_eq!(presence.sample(&logits, &[0, 0]).expect("amostra"), 1);
    // Fora da janela não há penalidade.
    assert_eq!(presence.sample(&logits, &[0, 1]).expect("amostra"), 0);
}
