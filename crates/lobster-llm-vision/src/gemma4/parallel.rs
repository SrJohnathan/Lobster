//! Execução paralela de operações do host usando o pool do Core CPU.
//!
//! O encoder mantém um caminho de referência em 1 thread (`pool == None`) e
//! usa [`for_each_rows`] para dividir linhas contíguas entre as threads
//! configuradas, sem alocar buffers por worker.

use std::ops::Range;

use lobster_core_cpu::ThreadPool;

/// Ponteiro copiável para escrita por intervalos disjuntos entre threads.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);

// SAFETY: [`for_each_rows`] só entrega cada linha a um worker por vez e a
// fatia emprestada permanece viva até `for_each_range` retornar.
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    // Cria o ponteiro a partir da fatia que ficará viva durante a chamada.
    fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr())
    }

    /// Fatia mutável de `len` elementos a partir do deslocamento `offset`.
    ///
    /// # Safety
    ///
    /// `offset..offset + len` precisa estar dentro da fatia original e ser
    /// disjunto de outros workers ativos.
    unsafe fn at(self, offset: usize) -> *mut T {
        // SAFETY: o deslocamento cabe na fatia original pelo contrato.
        unsafe { self.0.add(offset) }
    }
}

/// Executa `task(intervalo_de_linhas, fatia)` em intervalos disjuntos.
///
/// `out` precisa ter `rows * width` elementos. Sem pool (ou com uma linha só),
/// a tarefa roda uma única vez no chamador com `0..rows`.
pub(super) fn for_each_rows<F>(
    pool: Option<&ThreadPool>,
    rows: usize,
    width: usize,
    out: &mut [f32],
    task: F,
) where
    F: Fn(Range<usize>, &mut [f32]) + Sync,
{
    assert_eq!(
        rows.saturating_mul(width),
        out.len(),
        "saída incompatível com linhas"
    );
    let ptr = SendPtr::new(out);
    let run = move |range: Range<usize>| {
        // SAFETY: `for_each_range` distribui intervalos disjuntos dentro de
        // `0..rows`; `out` fica vivo até a chamada terminar. Cada índice é
        // escrito por uma única thread.
        // SAFETY: o intervalo está dentro de `0..rows` e a fatia fica viva até
        // a chamada terminar; cada linha é escrita por uma única thread.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(ptr.at(range.start * width), range.len() * width)
        };
        task(range, slice);
    };
    match pool.filter(|_| rows > 1) {
        Some(pool) => pool.for_each_range(rows, run),
        None => run(0..rows),
    }
}
