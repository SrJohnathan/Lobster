use super::*;
use crate::config::LlamaConfig;
use lobster_core_tensor::F16;

/// Configuração mínima para exercitar o cache.
fn config() -> LlamaConfig {
    LlamaConfig {
        architecture: crate::Architecture::Llama,
        n_vocab: 4,
        n_embd: 8,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 4,
        n_ffn: 8,
        context_length: 4,
        rms_epsilon: 1e-5,
        rope_theta: 10_000.0,
        rope_dim: 4,
    }
}

#[test]
fn escreve_e_le_posicoes_por_camada() {
    let mut cache = KvCache::new(&config(), 3).expect("cache");
    let k0 = Tensor::from_f32(Shape::new(vec![1, 4]), vec![1.0, 2.0, 3.0, 4.0]).expect("k0");
    let v0 = Tensor::from_f32(Shape::new(vec![1, 4]), vec![5.0, 6.0, 7.0, 8.0]).expect("v0");
    cache.write(0, 0, &k0, &v0).expect("escrever posição 0");

    // Posição 2 da camada 1, com chave em F16 para validar a conversão.
    let k2 = Tensor::from_f16(
        Shape::new(vec![1, 4]),
        vec![
            F16::from_f32(1.5),
            F16::from_f32(-2.0),
            F16::from_f32(0.25),
            F16::from_f32(4.0),
        ],
    )
    .expect("k2");
    let v2 = Tensor::from_f32(Shape::new(vec![1, 4]), vec![-1.0, 0.5, 2.0, 3.0]).expect("v2");
    cache.write(1, 2, &k2, &v2).expect("escrever posição 2");

    // O Cow precisa viver na variável: as fatias apontam para ele quando
    // o armazenamento é quantizado (aqui F32 empresta o tensor do cache).
    let keys0_cow = cache.keys(0);
    let keys0 = keys0_cow.as_f32().expect("cache F32");
    assert_eq!(&keys0[0..4], &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(&keys0[4..12], &[0.0; 8]);
    let values0_cow = cache.values(0);
    let values0 = values0_cow.as_f32().expect("cache F32");
    assert_eq!(&values0[0..4], &[5.0, 6.0, 7.0, 8.0]);

    let keys1_cow = cache.keys(1);
    let keys1 = keys1_cow.as_f32().expect("cache F32");
    assert_eq!(&keys1[0..8], &[0.0; 8]);
    assert_eq!(&keys1[8..12], &[1.5, -2.0, 0.25, 4.0]);
    let values1_cow = cache.values(1);
    let values1 = values1_cow.as_f32().expect("cache F32");
    assert_eq!(&values1[8..12], &[-1.0, 0.5, 2.0, 3.0]);

    assert!(matches!(
        cache.write(0, 3, &k0, &v0),
        Err(ModelError::ContextLengthExceeded { capacity: 3 })
    ));
}

/// Configuração com `head_dim` múltiplo de 32 (blocos Q8_0/Q4_0).
fn config32() -> LlamaConfig {
    LlamaConfig {
        architecture: crate::Architecture::Llama,
        n_vocab: 4,
        n_embd: 64,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 32,
        n_ffn: 64,
        context_length: 4,
        rms_epsilon: 1e-5,
        rope_theta: 10_000.0,
        rope_dim: 32,
    }
}

/// Maior erro absoluto entre dois vetores do mesmo tamanho.
fn max_err(actual: &[f32], expected: &[f32]) -> f32 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn kv_quantizado_round_trip_por_token_e_lote() {
    let mut cache =
        KvCache::new_with_dtypes(&config32(), 3, KvCacheDtype::Q4_0, KvCacheDtype::Q8_0)
            .expect("cache quantizado");
    assert_eq!(cache.keys_dtype(), KvCacheDtype::Q4_0);
    assert_eq!(cache.values_dtype(), KvCacheDtype::Q8_0);

    // Um token: 2 cabeças × 32 valores em [-1, 1).
    let k0: Vec<f32> = (0..64).map(|i| (i as f32 / 31.0) - 1.0).collect();
    let v0: Vec<f32> = (0..64).map(|i| 1.0 - (i as f32 / 31.0)).collect();
    let k_tensor = Tensor::from_f32(Shape::new(vec![2, 32]), k0.clone()).expect("k0");
    let v_tensor = Tensor::from_f32(Shape::new(vec![2, 32]), v0.clone()).expect("v0");
    cache
        .write(0, 1, &k_tensor, &v_tensor)
        .expect("escrever token");

    let keys = cache.keys(0);
    let stored = keys.as_f32().expect("leitura desquantizada F32");
    // Cabeça 0, posição 1: erro de quantização Q4_0 limitado pela escala.
    assert!(max_err(&stored[32..64], &k0[0..32]) < 0.2, "Q4_0 por token");
    // Cabeça 1 (offset 96), posição 1 (offset +32).
    assert!(
        max_err(&stored[128..160], &k0[32..64]) < 0.2,
        "Q4_0 segunda cabeça"
    );
    let values = cache.values(0);
    let stored_v = values.as_f32().expect("valores desquantizados F32");
    assert!(
        max_err(&stored_v[32..64], &v0[0..32]) < 0.02,
        "Q8_0 por token"
    );

    // Lote de dois tokens nas posições 0 e 1 da camada 1.
    let k_batch: Vec<f32> = (0..128).map(|i| ((i % 31) as f32 / 15.0) - 1.0).collect();
    let v_batch: Vec<f32> = (0..128).map(|i| 1.0 - ((i % 29) as f32 / 14.0)).collect();
    let k_batch_t = Tensor::from_f32(Shape::new(vec![2, 2, 32]), k_batch.clone()).expect("k lote");
    let v_batch_t = Tensor::from_f32(Shape::new(vec![2, 2, 32]), v_batch.clone()).expect("v lote");
    cache
        .write_batch(1, 0, &k_batch_t, &v_batch_t, 2)
        .expect("escrever lote");
    let keys1 = cache.keys(1);
    let stored1 = keys1.as_f32().expect("lote desquantizado");
    // Cabeça 0 do token 1 = segunda metade da cabeça 0 do lote achatado.
    assert!(
        max_err(&stored1[32..64], &k_batch[64..96]) < 0.2,
        "Q4_0 em lote"
    );
}

#[test]
fn kv_quantizado_rejeita_head_dim_sem_multiplo_do_bloco_e_parse_invalido() {
    // head_dim 4 não é múltiplo de 32.
    assert!(KvCache::new_with_dtypes(&config(), 4, KvCacheDtype::Q4_0, KvCacheDtype::F32).is_err());
    assert!(KvCache::new_with_dtypes(&config(), 4, KvCacheDtype::F32, KvCacheDtype::Q8_0).is_err());
    assert_eq!(
        KvCacheDtype::parse("q4_0").expect("parse"),
        KvCacheDtype::Q4_0
    );
    assert_eq!(
        KvCacheDtype::parse("F32").expect("parse"),
        KvCacheDtype::F32
    );
    assert!(KvCacheDtype::parse("q5_0").is_err());
}

#[test]
fn advance_respeita_capacidade_e_reset_zera_len() {
    let mut cache = KvCache::new(&config(), 2).expect("cache");
    cache.advance().expect("primeiro token");
    cache.advance().expect("segundo token");
    assert!(matches!(
        cache.advance(),
        Err(ModelError::ContextLengthExceeded { capacity: 2 })
    ));
    assert_eq!(cache.len(), 2);
    cache.reset();
    assert!(cache.is_empty());
    cache.advance().expect("após reset");
}
