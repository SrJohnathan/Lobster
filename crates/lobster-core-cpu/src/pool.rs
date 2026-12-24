//! Pool de threads persistente com espera ativa curta para baixa latência.
//!
//! O Rayon tem custo de sincronização de ~70 µs por chamada neste ambiente;
//! como o forward faz ~100 chamadas paralelas por token, este pool mantém os
//! workers girando por um curto período antes de dormir, reduzindo o custo de
//! acordar threads a poucos microssegundos. `execute` é serializado entre
//! chamadores concorrentes (um job por vez) e propaga pânicos de workers.

use std::any::Any;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use lobster_core_backend::BackendError;

/// Tempo máximo que um worker fica em espera ativa antes de dormir.
const SPIN_DURATION: Duration = Duration::from_micros(100);
/// Tempo de espera no condvar antes de voltar a girar (acorda por notificação).
const PARK_TIMEOUT: Duration = Duration::from_millis(5);

/// Ponteiro compartilhado para escrita em posições disjuntas pelos workers.
pub(crate) struct SharedPtr<T> {
    pointer: *mut T,
}

// SAFETY: o chamador garante que cada worker escreve apenas em posições
// distintas (faixas de linhas disjuntas) durante a execução do job.
unsafe impl<T: Send> Send for SharedPtr<T> {}
unsafe impl<T: Send> Sync for SharedPtr<T> {}

impl<T> SharedPtr<T> {
    /// Cria a ponte para o início de um buffer mutável.
    pub(crate) fn new(pointer: *mut T) -> Self {
        Self { pointer }
    }

    /// Escreve `value` na posição `index`.
    ///
    /// # Safety
    ///
    /// `index` precisa estar no buffer original e não pode ser acessado por
    /// outro worker ao mesmo tempo.
    pub(crate) unsafe fn write(&self, index: usize, value: T) {
        unsafe {
            self.pointer.add(index).write(value);
        }
    }

    /// Fatia mutável `[start..start + len]`.
    ///
    /// # Safety
    ///
    /// A faixa precisa estar no buffer original e não pode se sobrepor a
    /// faixas usadas por outros workers. O `&self` é intencional: o chamador
    /// garante que cada worker obtém uma faixa disjunta durante o job.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice_mut(&self, start: usize, len: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.pointer.add(start), len) }
    }
}

/// Tarefa copiável com ponteiro opaco para a closure do chamador.
#[derive(Clone, Copy)]
struct Job {
    data: *const (),
    call: unsafe fn(*const (), usize),
}

// SAFETY: a closure fica viva até `remaining` zerar; os dados são lidos de
// forma compartilhada (a closure exige `Sync`).
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

/// Estado compartilhado do job corrente.
struct State {
    job: Option<Job>,
    remaining: usize,
    panic: Option<Box<dyn Any + Send + 'static>>,
}

struct Inner {
    generation: AtomicUsize,
    shutdown: AtomicBool,
    state: Mutex<State>,
    start_cv: Condvar,
    done_cv: Condvar,
}

/// Pool persistente com `threads` trabalhadores contando o chamador.
pub(crate) struct SpinPool {
    threads: usize,
    inner: Arc<Inner>,
    dispatch: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for SpinPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpinPool")
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

impl SpinPool {
    /// Cria o pool com `threads` (mínimo 1; o chamador é o worker 0).
    ///
    /// # Errors
    ///
    /// Retorna [`BackendError::ThreadPoolFailed`] se uma thread não puder ser
    /// criada.
    pub(crate) fn new(threads: usize) -> Result<Self, BackendError> {
        let threads = threads.max(1);
        let inner = Arc::new(Inner {
            generation: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            state: Mutex::new(State {
                job: None,
                remaining: 0,
                panic: None,
            }),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(threads - 1);
        for index in 1..threads {
            let worker_inner = Arc::clone(&inner);
            let handle = thread::Builder::new()
                .name(format!("lobster-worker-{index}"))
                .spawn(move || worker_loop(worker_inner, index))
                .map_err(|_| BackendError::ThreadPoolFailed { threads })?;
            workers.push(handle);
        }
        Ok(Self {
            threads,
            inner,
            dispatch: Mutex::new(()),
            workers,
        })
    }

    /// Número de threads do pool (incluindo o chamador).
    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// Executa `task(worker)` em todos os workers; o worker 0 é o chamador.
    ///
    /// A chamada só retorna (ou propaga pânico) depois que todos os workers
    /// terminam, então a closure pode emprestar dados locais com segurança.
    pub(crate) fn execute<F>(&self, task: F)
    where
        F: Fn(usize) + Sync,
    {
        let _dispatch = self
            .dispatch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.threads == 1 {
            task(0);
            return;
        }
        let workers = self.threads - 1;

        unsafe fn call_task<F: Fn(usize) + Sync>(data: *const (), index: usize) {
            // SAFETY: `data` aponta para a closure viva durante o job.
            let task = unsafe { &*data.cast::<F>() };
            task(index);
        }

        {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            debug_assert!(state.job.is_none() && state.remaining == 0);
            state.job = Some(Job {
                data: (&raw const task).cast::<()>(),
                call: call_task::<F>,
            });
            state.remaining = workers;
            state.panic = None;
            self.inner.generation.fetch_add(1, Ordering::Release);
            self.inner.start_cv.notify_all();
        }

        let caller_result = catch_unwind(AssertUnwindSafe(|| task(0)));
        let worker_panic = {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while state.remaining > 0 {
                state = self
                    .inner
                    .done_cv
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            state.job = None;
            state.panic.take()
        };
        if let Err(payload) = caller_result {
            resume_unwind(payload);
        }
        if let Some(payload) = worker_panic {
            resume_unwind(payload);
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Release);
        self.inner.start_cv.notify_all();
        self.inner.done_cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Laço de um worker: gira brevemente, dorme no condvar e executa o job.
fn worker_loop(inner: Arc<Inner>, index: usize) {
    let mut seen = 0usize;
    loop {
        if inner.shutdown.load(Ordering::Relaxed) {
            return;
        }
        let mut generation = inner.generation.load(Ordering::Acquire);
        if generation == seen {
            let spin_start = Instant::now();
            let mut spins = 0u32;
            while generation == seen && !inner.shutdown.load(Ordering::Relaxed) {
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins & 0x3FF == 0 && spin_start.elapsed() >= SPIN_DURATION {
                    break;
                }
                generation = inner.generation.load(Ordering::Acquire);
            }
        }
        if generation == seen {
            let mut state = inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while inner.generation.load(Ordering::Acquire) == seen
                && !inner.shutdown.load(Ordering::Relaxed)
            {
                let (guard, timeout) = inner
                    .start_cv
                    .wait_timeout(state, PARK_TIMEOUT)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                state = guard;
                if timeout.timed_out() {
                    break;
                }
            }
            drop(state);
            if inner.shutdown.load(Ordering::Relaxed) {
                return;
            }
            generation = inner.generation.load(Ordering::Acquire);
            if generation == seen {
                continue;
            }
        }
        if inner.shutdown.load(Ordering::Relaxed) {
            return;
        }
        seen = generation;
        let job = {
            let state = inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match state.job {
                Some(job) => job,
                None => continue,
            }
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: o job aponta para a closure do chamador, viva até o
            // decremento de `remaining` abaixo.
            unsafe { (job.call)(job.data, index) }
        }));
        let mut state = inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Err(payload) = result {
            if state.panic.is_none() {
                state.panic = Some(payload);
            }
        }
        state.remaining -= 1;
        if state.remaining == 0 {
            inner.done_cv.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn executa_em_todos_os_workers() {
        let pool = SpinPool::new(4).expect("pool");
        let counts: [AtomicUsize; 4] = std::array::from_fn(|_| AtomicUsize::new(0));
        for _ in 0..50 {
            pool.execute(|worker| {
                counts[worker].fetch_add(1, Ordering::Relaxed);
            });
        }
        for count in &counts {
            assert_eq!(count.load(Ordering::Relaxed), 50);
        }
    }

    #[test]
    fn propaga_panico_do_worker_e_continua_utilizavel() {
        let pool = SpinPool::new(3).expect("pool");
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.execute(|worker| {
                if worker == 2 {
                    panic!("falha no worker");
                }
            });
        }));
        assert!(result.is_err());
        let total = AtomicUsize::new(0);
        pool.execute(|_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn propaga_panico_do_chamador() {
        let pool = SpinPool::new(2).expect("pool");
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.execute(|worker| {
                if worker == 0 {
                    panic!("falha no chamador");
                }
            });
        }));
        assert!(result.is_err());
        let total = AtomicUsize::new(0);
        pool.execute(|_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn serializa_execucoes_concorrentes() {
        let pool = Arc::new(SpinPool::new(3).expect("pool"));
        let barrier = Arc::new(Barrier::new(3));
        let mut handles = Vec::new();
        for _ in 0..3 {
            let pool = Arc::clone(&pool);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for _ in 0..20 {
                    let total = AtomicUsize::new(0);
                    pool.execute(|_| {
                        total.fetch_add(1, Ordering::Relaxed);
                    });
                    assert_eq!(total.load(Ordering::Relaxed), 3);
                }
            }));
        }
        for handle in handles {
            handle.join().expect("thread de teste");
        }
    }
}
