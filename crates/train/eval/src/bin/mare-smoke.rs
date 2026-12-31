//! Treino curto de fumaça da Maré em CPU: prova que a perda cai e gera texto.
//!
//! Uso: mare-smoke [passos] [variante: mare|c0|c1|c2] [checkpoint_saida]

use lobster_train_data::{smoke_corpus, windows};
use lobster_train_eval::perplexity;
use lobster_train_export::save_checkpoint;
use lobster_train_model::{Config, Model, Variant};
use lobster_train_optim::{lr_schedule, AdamW, AdamWConfig};
use lobster_train_tokenizer::Bpe;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(60);
    let variant = match args.get(2).map(|s| s.as_str()) {
        Some("c0") => Variant::C0Gpt,
        Some("c1") => Variant::C1Delta,
        Some("c2") => Variant::C2DeltaAttention,
        _ => Variant::Mare,
    };
    let ckpt = args.get(3).cloned();

    // Contagem real do Maré-1 pelo código.
    let mare1 = Model::new(Config::mare_1(), 1);
    println!(
        "Maré-1: {} parâmetros, {} bytes ativos/token (f32, conta teórica)",
        mare1.param_count(),
        mare1.active_bytes_per_token()
    );
    drop(mare1);

    let corpus = smoke_corpus();
    let tok = Bpe::train(corpus.as_bytes(), 512);
    let ids = tok.encode(&corpus);
    println!("corpus: {} bytes, {} tokens, vocab BPE {}", corpus.len(), ids.len(), tok.vocab_size());

    let mut cfg = Config::tiny(variant);
    cfg.vocab = tok.vocab_size();
    let mut model = Model::new(cfg, 42);
    println!("modelo de fumaça {:?}: {} parâmetros", variant, model.param_count());

    let seq = 48usize;
    let wins = windows(&ids, seq, seq / 2);
    let sizes: Vec<usize> = model.params.iter().map(|p| p.data.len()).collect();
    let mut opt = AdamW::new(
        AdamWConfig { lr: 3e-3, weight_decay: 0.01, ..Default::default() },
        &sizes,
    );
    let t0 = Instant::now();
    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    let mut tokens = 0usize;
    for step in 0..steps {
        let w = &wins[step % wins.len()];
        opt.set_lr(lr_schedule(step, steps, 5, 3e-3));
        let (loss, grads) = model.loss_and_grads(w, true);
        let mut params: Vec<Vec<f32>> = model.params.iter().map(|p| p.data.clone()).collect();
        opt.step(&mut params, &grads);
        for (p, data) in model.params.iter_mut().zip(params.into_iter()) {
            p.data = data;
        }
        tokens += w.len();
        if step == 0 { first_loss = loss; }
        last_loss = loss;
        if step % 10 == 0 || step + 1 == steps {
            println!("passo {:3} perda {:.4} ({:.1}s)", step, loss, t0.elapsed().as_secs_f32());
        }
    }
    let elapsed = t0.elapsed().as_secs_f32();
    println!(
        "treino: {} passos, {} tokens, {:.1}s ({:.0} tok/s), perda {:.4} -> {:.4}",
        steps, tokens, elapsed, tokens as f32 / elapsed, first_loss, last_loss
    );
    println!("perplexidade final: {:.2}", perplexity(&model, &wins[..4.min(wins.len())]));

    let prompt = tok.encode("A maré sobe e");
    let out = model.generate_greedy(&prompt, 40);
    println!("geração: {}", tok.decode(&out));

    if let Some(path) = ckpt {
        save_checkpoint(&model, std::path::Path::new(&path)).expect("salvar checkpoint");
        println!("checkpoint salvo em {}", path);
    }
}
