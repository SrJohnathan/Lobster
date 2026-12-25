//! Exporta 100 passos greedy e logits para comparação numérica externa.

use std::error::Error;
use std::io::{BufWriter, Write};

use lobster_llm_runtime::Runtime;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("informe o GGUF TinyLlama")?;
    let output = args.next().ok_or("informe o arquivo de saída")?;
    let runtime = Runtime::open_with_threads(model, 6)?;
    let mut session = runtime.new_session(128)?;
    let mut out = BufWriter::new(std::fs::File::create(output)?);
    let mut tokens = vec![1, 450, 7483, 310, 3444, 338];
    for step in 0..100 {
        runtime.forward(&mut session, &tokens)?;
        let logits = session.logits_values();
        if step == 0 {
            out.write_all(&u32::try_from(logits.len())?.to_le_bytes())?;
        }
        let mut best = 0;
        for index in 1..logits.len() {
            if logits[index] > logits[best] {
                best = index;
            }
        }
        let token = u32::try_from(best)?;
        out.write_all(&token.to_le_bytes())?;
        for value in logits {
            out.write_all(&value.to_le_bytes())?;
        }
        tokens.clear();
        tokens.push(token);
    }
    out.flush()?;
    Ok(())
}
