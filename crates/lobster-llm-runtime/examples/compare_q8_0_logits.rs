//! Compara logits do caminho Q8_0 inteiro com o caminho F32 em processos separados.

use std::error::Error;
use std::io::{self, Write};
use std::process::Command;

use lobster_llm_runtime::Runtime;

// Usa os mesmos tokens nos dois caminhos para evitar divergência autoregressiva.
fn child(model: &str) -> Result<(), Box<dyn Error>> {
    let runtime = Runtime::open_with_threads(model, 4)?;
    let mut session = runtime.new_session(64)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for tokens in [
        &[1, 450, 7483, 310, 3444, 338][..],
        &[278],
        &[263],
        &[29958],
    ] {
        runtime.forward(&mut session, tokens)?;
        for value in session.logits_values() {
            out.write_all(&value.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

// Compara cada posição por erro relativo L2 e cosseno.
fn compare(reference: &[u8], actual: &[u8]) -> Result<(), Box<dyn Error>> {
    if reference.len() != actual.len() || reference.len() % 16 != 0 || reference.is_empty() {
        return Err("saídas de logits incompatíveis".into());
    }
    let bytes_per_position = reference.len() / 4;
    for (position, (r, a)) in reference
        .chunks_exact(bytes_per_position)
        .zip(actual.chunks_exact(bytes_per_position))
        .enumerate()
    {
        let mut rr = 0.0f64;
        let mut aa = 0.0f64;
        let mut ra = 0.0f64;
        let mut error = 0.0f64;
        let mut tops = [(0usize, f32::NEG_INFINITY); 2];
        for (index, (r, a)) in r.chunks_exact(4).zip(a.chunks_exact(4)).enumerate() {
            let r = f32::from_le_bytes(r.try_into()?);
            let a = f32::from_le_bytes(a.try_into()?);
            if !r.is_finite() || !a.is_finite() {
                return Err("logit não finito".into());
            }
            if r > tops[0].1 {
                tops[0] = (index, r);
            }
            if a > tops[1].1 {
                tops[1] = (index, a);
            }
            let (r, a) = (f64::from(r), f64::from(a));
            rr += r * r;
            aa += a * a;
            ra += r * a;
            error += (r - a).powi(2);
        }
        let rel = (error / rr.max(1e-30)).sqrt();
        let cosine = ra / (rr.sqrt() * aa.sqrt()).max(1e-30);
        println!(
            "posição={position} rel_l2={rel:.6} cosine={cosine:.8} top1={}/{}",
            tops[0].0, tops[1].0
        );
        if rel >= 0.03 || cosine <= 0.999 {
            return Err("diferença de logits acima da tolerância".into());
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--child") {
        return child(args.get(1).ok_or("modelo ausente")?);
    }
    let model = args.first().ok_or("informe o caminho do GGUF TinyLlama")?;
    let exe = std::env::current_exe()?;
    let mut outputs = Vec::new();
    for mode in ["0", "1"] {
        let output = Command::new(&exe)
            .args(["--child", model])
            .env("LOBSTER_Q8_0_INTEGER", mode)
            .output()?;
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
        }
        outputs.push(output.stdout);
    }
    compare(&outputs[0], &outputs[1])
}
