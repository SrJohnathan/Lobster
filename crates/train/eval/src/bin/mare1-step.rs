//! Um passo de treino do Maré-1 completo (~9,6M) para medir tempo real.
//!
//! Uso: mare1-step [passos] [sequencia]

use lobster_train_data::Rng;
use lobster_train_model::{Config, Model};
use lobster_train_optim::{AdamW, AdamWConfig};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);
    let seq: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(128);
    let mut model = Model::new(Config::mare_1(), 1);
    println!("Maré-1: {} parâmetros", model.param_count());
    let mut rng = Rng::new(9);
    let ids: Vec<u32> = (0..seq).map(|_| rng.below(8192) as u32).collect();
    let sizes: Vec<usize> = model.params.iter().map(|p| p.data.len()).collect();
    let mut opt = AdamW::new(AdamWConfig::default(), &sizes);
    for step in 0..steps {
        let t0 = Instant::now();
        let (loss, grads) = model.loss_and_grads(&ids, true);
        let mut params: Vec<Vec<f32>> = model.params.iter().map(|p| p.data.clone()).collect();
        opt.step(&mut params, &grads);
        for (p, data) in model.params.iter_mut().zip(params.into_iter()) {
            p.data = data;
        }
        let dt = t0.elapsed().as_secs_f32();
        println!("passo {} perda {:.4} {:.2}s ({:.0} tok/s de treino)", step, loss, dt, seq as f32 / dt);
    }
}
