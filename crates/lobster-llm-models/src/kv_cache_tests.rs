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

    let keys0 = cache.keys(0).as_f32().expect("cache F32");
    assert_eq!(&keys0[0..4], &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(&keys0[4..12], &[0.0; 8]);
    let values0 = cache.values(0).as_f32().expect("cache F32");
    assert_eq!(&values0[0..4], &[5.0, 6.0, 7.0, 8.0]);

    let keys1 = cache.keys(1).as_f32().expect("cache F32");
    assert_eq!(&keys1[0..8], &[0.0; 8]);
    assert_eq!(&keys1[8..12], &[1.5, -2.0, 0.25, 4.0]);
    let values1 = cache.values(1).as_f32().expect("cache F32");
    assert_eq!(&values1[8..12], &[-1.0, 0.5, 2.0, 3.0]);

    assert!(matches!(
        cache.write(0, 3, &k0, &v0),
        Err(ModelError::ContextLengthExceeded { capacity: 3 })
    ));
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
