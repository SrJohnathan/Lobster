//! Mede leitura sequencial de RAM sem afinidade, fora do caminho de inferência.

use std::hint::black_box;
use std::sync::Barrier;
use std::time::Instant;

const PASSES: u64 = 4;

// Acumulações independentes permitem vetorização automática da leitura.
fn read_sum(data: &[u64]) -> u64 {
    let mut sums = [0u64; 4];
    let mut chunks = data.chunks_exact(4);
    for chunk in &mut chunks {
        for (sum, &value) in sums.iter_mut().zip(chunk) {
            *sum = sum.wrapping_add(value);
        }
    }
    chunks.remainder().iter().fold(
        sums.into_iter().fold(0u64, u64::wrapping_add),
        |sum, &value| sum.wrapping_add(value),
    )
}

// A barreira exclui a criação das threads do intervalo medido.
fn measure(data: &[u64], threads: usize) -> (f64, u64) {
    let barrier = Barrier::new(threads + 1);
    std::thread::scope(|scope| {
        let mut workers = Vec::with_capacity(threads);
        let chunk_size = data.len().div_ceil(threads);
        for chunk in data.chunks(chunk_size) {
            let barrier = &barrier;
            workers.push(scope.spawn(move || {
                barrier.wait();
                (0..PASSES).fold(0u64, |sum, _| {
                    sum.wrapping_add(black_box(read_sum(black_box(chunk))))
                })
            }));
        }
        // Le tamanhos suficientes para produzir exatamente uma faixa por thread.
        assert_eq!(workers.len(), threads);
        let start = Instant::now();
        barrier.wait();
        let checksum = workers.into_iter().fold(0u64, |sum, worker| {
            sum.wrapping_add(worker.join().expect("worker de leitura"))
        });
        (start.elapsed().as_secs_f64(), checksum)
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mib: usize = std::env::args()
        .nth(1)
        .as_deref()
        .unwrap_or("512")
        .parse()?;
    let count = mib.checked_mul(1024 * 1024).ok_or("tamanho excedido")? / 8;
    // Um múltiplo comum dos números de threads mantém todas as faixas presentes.
    let count = count / 240 * 240;
    if count == 0 {
        return Err("buffer pequeno demais".into());
    }
    let bytes = (count as u64)
        .checked_mul(8)
        .and_then(|size| size.checked_mul(PASSES))
        .ok_or("volume de leitura excedido")?;
    let mut data = Vec::new();
    data.try_reserve_exact(count)?;
    data.resize(count, 0x1234_5678_9abc_def1u64);
    let expected = read_sum(&data).wrapping_mul(PASSES);
    for round in 0..5 {
        let modes = [1, 4, 6, 10, 16];
        for offset in 0..modes.len() {
            let threads = modes[(round + offset) % modes.len()];
            let (seconds, checksum) = measure(&data, threads);
            assert_eq!(checksum, expected);
            let gb_s = bytes as f64 / seconds / 1e9;
            println!(
                "round={round} threads={threads} bytes={bytes} seconds={seconds:.6} gb_s={gb_s:.3}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{PASSES, measure, read_sum};

    #[test]
    fn soma_inclui_resto_e_wraparound() {
        assert_eq!(read_sum(&[]), 0);
        assert_eq!(read_sum(&[u64::MAX, 1, 2, 3, 4]), 9);
    }

    #[test]
    fn threads_preservam_soma() {
        let data: Vec<u64> = (0..240).collect();
        let expected = read_sum(&data).wrapping_mul(PASSES);
        for threads in [1, 4, 6, 10, 16] {
            assert_eq!(measure(&data, threads).1, expected);
        }
    }
}
