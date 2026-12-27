//! Esqueleto do Qwen4 da Fase B1: embedding, HC com bloco identidade e cabeça.

use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};
use lobster_llm_gguf::GgufSet;

use crate::error::ModelError;

use super::config::Qwen4Config;
use super::hc;
use super::weights::Qwen4Weights;

/// Modelo Qwen4 mínimo da Fase B1: hyper-connections com bloco identidade.
///
/// O forward aplica embedding → (HC mix → bloco identidade → HC combine) por
/// camada do tronco → cabeça HC final, e a matriz de saída para os logits.
/// Atenção, delta net, PLE e MoE entram nas fases B2–B5.
pub struct Qwen4Model {
    config: Qwen4Config,
    weights: Qwen4Weights,
}

impl std::fmt::Debug for Qwen4Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Model")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Qwen4Model {
    /// Carrega e valida configuração e pesos do esqueleto a partir de um [`GgufSet`].
    ///
    /// # Errors
    ///
    /// Retorna erro de metadados inválidos, tensor ausente, forma divergente
    /// ou tipo não suportado.
    pub fn from_gguf(set: &GgufSet) -> Result<Self, ModelError> {
        let config = Qwen4Config::from_gguf(set)?;
        let weights = Qwen4Weights::load(set, &config)?;
        Ok(Self { config, weights })
    }

    /// Configuração validada do modelo.
    #[must_use]
    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Executa o forward do esqueleto para um token e devolve o estado oculto.
    ///
    /// `token` precisa ser menor que `n_vocab`; o resultado tem `n_embd`
    /// valores F32 após a cabeça HC final. Os buffers são alocados por chamada
    /// (o workspace reutilizável entra com o forward completo na Fase B5).
    ///
    /// # Errors
    ///
    /// Retorna [`ModelError::TokenOutOfRange`], erro de backend ao carregar o
    /// embedding ou executar os produtos, ou configuração incompatível.
    pub fn forward_hidden(
        &self,
        backend: &dyn Backend,
        token: u32,
    ) -> Result<Vec<f32>, ModelError> {
        let n_vocab = self.config.n_vocab;
        let n_embd = self.config.n_embd;
        let hc_count = self.config.hc_count;
        if token as usize >= n_vocab {
            return Err(ModelError::TokenOutOfRange {
                token,
                vocab: n_vocab,
            });
        }
        let mut scratch = self.weights.head.scratch()?;
        let mut embedding = Tensor::zeros_f32(Shape::new(vec![n_embd]))?;
        backend.embedding(&self.weights.token_embd, token as usize, &mut embedding)?;
        let embedding = embedding
            .as_f32()
            .ok_or(ModelError::InvalidConfig("embedding deve ser F32"))?;
        // O residual começa como `hc` cópias idênticas do embedding.
        let mut residual = Vec::with_capacity(hc_count * n_embd);
        for _ in 0..hc_count {
            residual.extend_from_slice(embedding);
        }
        let mut mixed = vec![0.0f32; n_embd];
        let mut inject = vec![0.0f32; hc_count];
        for layer in &self.weights.layers {
            layer.attn.mix(
                backend,
                &residual,
                &mut mixed,
                Some(&mut inject),
                &mut scratch,
            )?;
            hc::combine(&mut residual, &mixed, &inject, n_embd)?;
            layer.ffn.mix(
                backend,
                &residual,
                &mut mixed,
                Some(&mut inject),
                &mut scratch,
            )?;
            hc::combine(&mut residual, &mixed, &inject, n_embd)?;
        }
        let mut hidden = vec![0.0f32; n_embd];
        self.weights
            .head
            .mix(backend, &residual, &mut hidden, None, &mut scratch)?;
        Ok(hidden)
    }

    /// Calcula os logits `[n_vocab]` a partir de um estado oculto F32.
    ///
    /// Usa `output.weight` ou, se ausente, reutiliza `token_embd.weight`.
    /// Erros: estado oculto com dimensão diferente de `n_embd` ou erro do backend.
    pub fn logits(&self, backend: &dyn Backend, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        let n_embd = self.config.n_embd;
        if hidden.len() != n_embd {
            return Err(ModelError::InvalidConfig(
                "estado oculto Qwen4 com dimensão inválida",
            ));
        }
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut input = Tensor::zeros_f32(Shape::new(vec![n_embd]))?;
        input
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("entrada de saída deve ser F32"))?
            .copy_from_slice(hidden);
        let mut logits = Tensor::zeros_f32(Shape::new(vec![self.config.n_vocab]))?;
        backend.mat_vec(output, &input, &mut logits)?;
        let data = logits
            .as_f32()
            .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
        Ok(data.to_vec())
    }
}
