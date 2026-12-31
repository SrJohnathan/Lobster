//! Avaliação: perplexidade e agulha sintética simples.

use lobster_train_data::{synthetic_example, Rng};
use lobster_train_model::Model;

/// Perplexidade média sobre janelas de tokens.
pub fn perplexity(model: &Model, windows: &[Vec<u32>]) -> f32 {
    if windows.is_empty() { return f32::NAN; }
    let loss: f32 = windows.iter().map(|w| model.loss_and_grads(w, false).0).sum::<f32>()
        / windows.len() as f32;
    loss.exp()
}

/// Acurácia de agulha sintética: gerar o valor depois da consulta.
/// Vocabulário do modelo precisa cobrir os ids sintéticos (< 4096).
pub fn needle_accuracy(model: &Model, n: usize, distance: usize, seed: u64) -> f32 {
    let mut rng = Rng::new(seed);
    let mut hits = 0usize;
    for _ in 0..n {
        let ex = synthetic_example(&mut rng, 8, distance, model.config.page_size);
        let prompt = &ex.ids[..=ex.query_pos];
        let out = model.generate_greedy(prompt, 1);
        if *out.last().unwrap() == ex.answer {
            hits += 1;
        }
    }
    hits as f32 / n.max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use lobster_train_model::{Config, Variant};
    #[test]
    fn perplexidade_finita() {
        let m = Model::new(Config::tiny(Variant::Mare), 2);
        let w = vec![(0..32u32).map(|i| i % 256).collect::<Vec<_>>()];
        let p = perplexity(&m, &w);
        assert!(p.is_finite() && p > 1.0);
    }
}
