//! Amostragem de logits para geração: temperatura, top-k, top-p, min-p e
//! penalidade de repetição, com RNG determinístico (xorshift64*).

use std::collections::BTreeMap;

use crate::error::RuntimeError;
use crate::rng::Rng;

/// Parâmetros de amostragem de um token.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// Temperatura (`0` = greedy; valores maiores achatam a distribuição).
    pub temperature: f32,
    /// Mantém apenas os `top_k` tokens mais prováveis (`0` desativa).
    pub top_k: usize,
    /// Amostragem de núcleo: mantém o menor prefixo com probabilidade `top_p`.
    pub top_p: f32,
    /// Descarta tokens com probabilidade menor que `min_p * maior_probabilidade`.
    pub min_p: f32,
    /// Penalidade aplicada a tokens já presentes no contexto (`1.0` desativa).
    pub repetition_penalty: f32,
    /// Penalidade proporcional à frequência do token na janela recente (soma).
    pub frequency_penalty: f32,
    /// Penalidade fixa para tokens já presentes na janela recente (soma).
    pub presence_penalty: f32,
    /// Quantidade de tokens recentes considerados pela penalidade.
    pub repeat_last_n: usize,
    /// Semente do gerador pseudoaleatório.
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.1,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

impl SamplingParams {
    /// Configuração greedy (temperatura zero, sem penalidade).
    #[must_use]
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_last_n: 0,
            seed: 0,
        }
    }

    /// Valida os parâmetros antes de criar um [`Sampler`].
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::InvalidSampling`] para valores não finitos ou
    /// fora das faixas aceitas.
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(RuntimeError::InvalidSampling(
                "temperature precisa ser finita e >= 0",
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(RuntimeError::InvalidSampling(
                "top_p precisa estar em (0, 1]",
            ));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(RuntimeError::InvalidSampling(
                "min_p precisa estar em [0, 1]",
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(RuntimeError::InvalidSampling(
                "repetition_penalty precisa ser finito e > 0",
            ));
        }
        if !self.frequency_penalty.is_finite() || !self.presence_penalty.is_finite() {
            return Err(RuntimeError::InvalidSampling(
                "frequency_penalty e presence_penalty precisam ser finitos",
            ));
        }
        Ok(())
    }
}

/// Configuração de uma geração completa.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationConfig {
    /// Máximo de tokens novos gerados.
    pub max_new_tokens: usize,
    /// Parâmetros de amostragem.
    pub sampling: SamplingParams,
    /// Tokens de fim de geração, EOG (não emitidos nem incluídos no resultado).
    pub eos_tokens: Vec<u32>,
}

impl GenerationConfig {
    /// Configuração greedy com limite de tokens e EOS opcional.
    #[must_use]
    pub fn greedy(max_new_tokens: usize, eos_token: Option<u32>) -> Self {
        Self {
            max_new_tokens,
            sampling: SamplingParams::greedy(),
            eos_tokens: eos_token.into_iter().collect(),
        }
    }
}

/// Token amostrado com sua logprob e os principais candidatos.
#[derive(Debug, Clone, PartialEq)]
pub struct SampledToken {
    /// Token escolhido.
    pub token: u32,
    /// Logprob natural do token escolhido sob a distribuição dos logits
    /// ajustados (penalidades e temperatura; greedy usa temperatura 1).
    pub logprob: f32,
    /// Até `top_logprobs` candidatos mais prováveis `(token, logprob)`, em
    /// ordem decrescente de logprob (empate pelo menor índice).
    pub top_logprobs: Vec<(u32, f32)>,
}

/// Amostrador com estado de RNG próprio; reutilizado a cada passo de geração.
pub struct Sampler {
    params: SamplingParams,
    rng: Rng,
}

impl Sampler {
    /// Cria o amostrador validando os parâmetros.
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::InvalidSampling`] para parâmetros inválidos.
    pub fn new(params: SamplingParams) -> Result<Self, RuntimeError> {
        params.validate()?;
        let rng = Rng::new(params.seed);
        Ok(Self { params, rng })
    }

    /// Parâmetros em uso.
    #[must_use]
    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// Escolhe o próximo token a partir dos logits e do contexto já processado.
    ///
    /// `context` é usado apenas pela penalidade de repetição (últimos
    /// `repeat_last_n` tokens). Logits `NaN`/infinitos são ignorados.
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::InvalidSampling`] se não houver logits finitos.
    pub fn sample(&mut self, logits: &[f32], context: &[u32]) -> Result<u32, RuntimeError> {
        let mut scores = self.prepare_scores(logits, context)?;
        self.sample_scores(&mut scores)
    }

    /// Amostra o próximo token e devolve também sua logprob e os principais
    /// candidatos (até `top_logprobs`, em ordem decrescente).
    ///
    /// A logprob é calculada sobre todos os logits finitos após as penalidades
    /// de repetição e com a temperatura configurada (greedy usa temperatura 1),
    /// independentemente dos filtros de amostragem (top-k/top-p/min-p).
    ///
    /// # Errors
    ///
    /// Retorna [`RuntimeError::InvalidSampling`] se não houver logits finitos.
    pub fn sample_with_logprobs(
        &mut self,
        logits: &[f32],
        context: &[u32],
        top_logprobs: usize,
    ) -> Result<SampledToken, RuntimeError> {
        let mut scores = self.prepare_scores(logits, context)?;
        let token = self.sample_scores(&mut scores)?;
        let temperature = if self.params.temperature > 0.0 {
            self.params.temperature
        } else {
            1.0
        };
        let max = scores
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return Err(RuntimeError::InvalidSampling(
                "logits sem valores numéricos",
            ));
        }
        let mut sum = 0.0f64;
        for &score in &scores {
            if score.is_finite() {
                sum += f64::from((score - max) / temperature).exp();
            }
        }
        let log_sum = sum.ln();
        let mut all: Vec<(u32, f32)> = Vec::with_capacity(scores.len());
        let mut chosen_logprob = f32::NEG_INFINITY;
        for (index, &score) in scores.iter().enumerate() {
            if !score.is_finite() {
                continue;
            }
            let id = u32::try_from(index)
                .map_err(|_| RuntimeError::InvalidSampling("índice de token excede u32"))?;
            let logprob =
                ((f64::from(score) - f64::from(max)) / f64::from(temperature) - log_sum) as f32;
            if id == token {
                chosen_logprob = logprob;
            }
            all.push((id, logprob));
        }
        if top_logprobs > 0 {
            all.sort_by(|left, right| {
                right
                    .1
                    .total_cmp(&left.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
            all.truncate(top_logprobs);
        } else {
            all.clear();
        }
        Ok(SampledToken {
            token,
            logprob: chosen_logprob,
            top_logprobs: all,
        })
    }

    // Aplica penalidades e converte logits não finitos em -infinito.
    fn prepare_scores(&self, logits: &[f32], context: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        if logits.is_empty() {
            return Err(RuntimeError::InvalidSampling("logits vazios"));
        }
        let mut scores: Vec<f32> = logits
            .iter()
            .map(|&value| {
                if value.is_finite() {
                    value
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        if self.params.repeat_last_n > 0
            && (self.params.repetition_penalty != 1.0
                || self.params.frequency_penalty != 0.0
                || self.params.presence_penalty != 0.0)
        {
            let start = context.len().saturating_sub(self.params.repeat_last_n);
            let window = &context[start..];
            if self.params.repetition_penalty != 1.0 {
                for &token in window {
                    if let Some(score) = scores.get_mut(token as usize) {
                        if *score > 0.0 {
                            *score /= self.params.repetition_penalty;
                        } else {
                            *score *= self.params.repetition_penalty;
                        }
                    }
                }
            }
            if self.params.frequency_penalty != 0.0 || self.params.presence_penalty != 0.0 {
                let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
                for &token in window {
                    *counts.entry(token).or_insert(0) += 1;
                }
                for (token, count) in counts {
                    if let Some(score) = scores.get_mut(token as usize) {
                        *score -= self.params.frequency_penalty * count as f32
                            + self.params.presence_penalty;
                    }
                }
            }
        }
        Ok(scores)
    }

    // Escolhe o token a partir dos scores já preparados.
    fn sample_scores(&mut self, scores: &mut [f32]) -> Result<u32, RuntimeError> {
        if self.params.temperature <= 0.0 || self.params.top_k == 1 {
            return argmax(scores);
        }

        let max = scores
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return Err(RuntimeError::InvalidSampling(
                "logits sem valores numéricos",
            ));
        }

        let temperature = self.params.temperature;
        let mut candidates: Vec<(u32, f32)> = scores
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_finite())
            .map(|(index, &value)| (index as u32, ((value - max) / temperature).exp()))
            .collect();
        candidates.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        if self.params.top_k > 0 && candidates.len() > self.params.top_k {
            candidates.truncate(self.params.top_k);
        }
        if self.params.min_p > 0.0 {
            let threshold = candidates[0].1 * self.params.min_p;
            candidates.retain(|&(_, probability)| probability >= threshold);
        }
        let total: f32 = candidates.iter().map(|&(_, probability)| probability).sum();
        if self.params.top_p < 1.0 && total > 0.0 {
            let mut cumulative = 0.0f32;
            let mut keep = 0usize;
            for (index, &(_, probability)) in candidates.iter().enumerate() {
                cumulative += probability / total;
                keep = index + 1;
                if cumulative >= self.params.top_p {
                    break;
                }
            }
            candidates.truncate(keep);
        }

        let weight_sum: f64 = candidates
            .iter()
            .map(|&(_, probability)| f64::from(probability))
            .sum();
        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            return argmax(scores);
        }
        let draw = self.rng.next_f64() * weight_sum;
        let mut accumulated = 0.0f64;
        for &(token, probability) in &candidates {
            accumulated += f64::from(probability);
            if draw < accumulated {
                return Ok(token);
            }
        }
        Ok(candidates.last().map_or(0, |&(token, _)| token))
    }
}

/// Maior logit finito, mantendo o menor índice em empates.
fn argmax(scores: &[f32]) -> Result<u32, RuntimeError> {
    let mut best: Option<(usize, f32)> = None;
    for (index, &value) in scores.iter().enumerate() {
        if !value.is_finite() {
            continue;
        }
        if best.is_none_or(|(_, current)| value > current) {
            best = Some((index, value));
        }
    }
    let (index, _) = best.ok_or(RuntimeError::InvalidSampling(
        "logits sem valores numéricos",
    ))?;
    u32::try_from(index).map_err(|_| RuntimeError::InvalidSampling("índice de token excede u32"))
}

#[cfg(test)]
#[path = "sampling_tests.rs"]
mod tests;
