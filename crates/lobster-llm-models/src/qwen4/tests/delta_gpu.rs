//! Testes do caminho híbrido da delta net: os produtos densos grandes
//! (`qkv`/`z` e `output`) precisam rodar no backend `gpu` e o resultado deve
//! ser idêntico ao caminho só-CPU.

use std::sync::atomic::{AtomicUsize, Ordering};

use lobster_core_backend::{Backend, BackendError, RopeParams};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::Tensor;

use super::delta_ref::{
    CHANNELS, DeltaRefWeights, N_EMBD, VALUE_DIM, build_layer, matrix, pseudo_values, test_config,
    weights,
};
use crate::qwen4::Qwen4Cache;
use crate::qwen4::delta_net::{BetaAlphaWeights, DeltaNetLayer, QkvzWeights};

/// Backend que delega tudo ao CPU e conta chamadas de `mat_vec`.
struct SpyBackend<'a> {
    inner: &'a CpuBackend,
    mat_vec_calls: AtomicUsize,
}

impl Backend for SpyBackend<'_> {
    fn mat_vec(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        self.mat_vec_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.mat_vec(weight, input, output)
    }

    fn rms_norm(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        self.inner.rms_norm(input, weight, epsilon, output)
    }

    fn rope(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError> {
        self.inner.rope(input, params)
    }

    fn attention(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        seq_len: usize,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        self.inner
            .attention(query, keys, values, seq_len, scale, output)
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        self.inner.swiglu(gate, up, output)
    }

    fn add(&self, a: &Tensor, b: &Tensor, output: &mut Tensor) -> Result<(), BackendError> {
        self.inner.add(a, b, output)
    }

    fn add_bias_in_place(&self, input: &mut Tensor, bias: &Tensor) -> Result<(), BackendError> {
        self.inner.add_bias_in_place(input, bias)
    }

    fn embedding(
        &self,
        table: &Tensor,
        token: usize,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        self.inner.embedding(table, token, output)
    }

    fn mat_mul(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        self.inner.mat_mul(weight, input, output)
    }

    fn embedding_batch(
        &self,
        table: &Tensor,
        tokens: &[u32],
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        self.inner.embedding_batch(table, tokens, output)
    }

    fn rms_norm_batch(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        self.inner.rms_norm_batch(input, weight, epsilon, output)
    }

    fn rope_batch(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError> {
        self.inner.rope_batch(input, params)
    }

    fn attention_batch(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        start_position: usize,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        self.inner
            .attention_batch(query, keys, values, start_position, scale, output)
    }
}

// Compara dois vetores bit a bit.
fn assert_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: tamanho");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{label}[{index}]: {a} vs {e}");
    }
}

// Roda o mesmo prefixo pelos caminhos CPU, híbrido (`Some(gpu)`) e com
// `gpu = None`, comparando saídas bit a bit.
fn compara_caminhos(layer: &DeltaNetLayer, config: &crate::qwen4::config::Qwen4Config) -> usize {
    let backend = CpuBackend::default();
    let spy = SpyBackend {
        inner: &backend,
        mat_vec_calls: AtomicUsize::new(0),
    };
    let inputs: Vec<Vec<f32>> = (0..5)
        .map(|t| pseudo_values(500 + t as u64, N_EMBD, 0.6))
        .collect();
    let mut cache_cpu = Qwen4Cache::new(config, 16).expect("cache cpu");
    let mut cache_hib = Qwen4Cache::new(config, 16).expect("cache híbrido");
    let mut cache_none = Qwen4Cache::new(config, 16).expect("cache sem gpu");
    for input in &inputs {
        let esperado = layer
            .forward_token(&backend, input, &mut cache_cpu)
            .expect("forward cpu");
        let hibrido = layer
            .forward_token_with_gpu(&backend, Some(&spy), input, &mut cache_hib)
            .expect("forward híbrido");
        let sem_gpu = layer
            .forward_token_with_gpu(&backend, None, input, &mut cache_none)
            .expect("forward sem gpu");
        assert_bits_eq(&hibrido, &esperado, "híbrido x cpu");
        assert_bits_eq(&sem_gpu, &esperado, "sem gpu x cpu");
        cache_cpu.advance().expect("avançar cpu");
        cache_hib.advance().expect("avançar híbrido");
        cache_none.advance().expect("avançar sem gpu");
    }
    assert_eq!(cache_hib.len(), inputs.len());
    spy.mat_vec_calls.load(Ordering::SeqCst)
}

#[test]
fn hibrido_com_qkvz_combinado_usa_gpu_em_qkvz_e_saida() {
    let config = test_config();
    let w = weights();
    let layer = build_layer(&config, &w);
    let chamadas = compara_caminhos(&layer, &config);
    // Dois produtos densos por token: `qkv`/`z` combinado e `output`.
    assert_eq!(chamadas, 2 * 5);
}

#[test]
fn hibrido_com_qkvz_separado_usa_gpu_nos_tres_produtos() {
    let config = test_config();
    let w: DeltaRefWeights = weights();
    let separado = DeltaNetLayer::new(
        0,
        &config,
        QkvzWeights::Separate {
            qkv: matrix(&w.qkv_gate[..CHANNELS * N_EMBD], CHANNELS, N_EMBD),
            gate: matrix(&w.qkv_gate[CHANNELS * N_EMBD..], VALUE_DIM, N_EMBD),
        },
        BetaAlphaWeights::Merged(matrix(&w.beta_alpha, 2 * 4, N_EMBD)),
        w.conv.clone(),
        w.dt.clone(),
        w.ssm_a.clone(),
        w.norm.clone(),
        matrix(&w.output, N_EMBD, VALUE_DIM),
    )
    .expect("camada separada");
    let chamadas = compara_caminhos(&separado, &config);
    // Três produtos densos por token: `qkv`, `gate` e `output`.
    assert_eq!(chamadas, 3 * 5);
}
