//! Pool de threads persistente com barreira atômica e espera ativa curta.
//!
//! No caminho quente de inferência (dezenas de despachos paralelos por token),
//! o chamador e os workers coordenam via variáveis atômicas (`generation`,
//! `remaining`), sem adquirir `Mutex` quando os workers estão girando. Os
//! workers só dormem no `Condvar` após `SPIN_DURATION` de ociosidade, com
//! protocolo `SeqCst` livre de *lost wakeup*. `execute` é serializado entre
//! chamadores concorrentes e propaga pânicos de workers.

use std::any::Any;
use std::cell::UnsafeCell;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use lobster_core_backend::BackendError;

/// Tempo máximo que um worker (ou o chamador) gira antes de dormir no condvar.
///
/// Mantido curto (100 µs) para não disputar boost/energia/SMT com a thread
/// principal durante operações single-thread longas (ex.: atenção em lote).
const SPIN_DURATION: Duration = Duration::from_micros(100);
/// Tempo de espera no condvar antes de reavaliar o estado.
const PARK_TIMEOUT: Duration = Duration::from_millis(5);

/// Tarefa copiável com ponteiro opaco para a closure do chamador.
#[derive(Clone, Copy)]
struct Job {
    data: *const (),
    call: unsafe fn(*const (), usize),
}

// SAFETY: a closure permanece viva até `remaining` zerar; os dados são lidos
// de forma compartilhada (a closure exige `Sync`).
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Inner {
    generation: AtomicUsize,
    shutdown: AtomicBool,
    remaining: AtomicUsize,
    parked_workers: AtomicUsize,
    caller_waiting: AtomicBool,
    panic_flag: AtomicBool,
    job: UnsafeCell<Option<Job>>,
    panic_state: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    park_mutex: Mutex<()>,
    done_mutex: Mutex<()>,
    start_cv: Condvar,
    done_cv: Condvar,
}

// SAFETY: `job` só é escrito pelo chamador sob `dispatch` com `remaining == 0`
// antes de `generation.fetch_add(1, SeqCst)`. Os workers só leem `job` após
// observar o novo `generation` (`Acquire`/`SeqCst`) e concluem a leitura antes
// de decrementar `remaining` (`SeqCst`). Não há corrida de dados possível.
unsafe impl Sync for Inner {}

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
            remaining: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            caller_waiting: AtomicBool::new(false),
            panic_flag: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            panic_state: Mutex::new(None),
            park_mutex: Mutex::new(()),
            done_mutex: Mutex::new(()),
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
            // SAFETY: `data` aponta para a closure viva durante todo o job.
            let task = unsafe { &*data.cast::<F>() };
            task(index);
        }

        // SAFETY: `dispatch` garante exclusividade e `remaining` é 0 ao iniciar.
        unsafe {
            *self.inner.job.get() = Some(Job {
                data: (&raw const task).cast::<()>(),
                call: call_task::<F>,
            });
        }
        self.inner.panic_flag.store(false, Ordering::Release);
        self.inner.remaining.store(workers, Ordering::Release);
        // `SeqCst` pareado com o lado do worker impede *lost wakeup*.
        self.inner.generation.fetch_add(1, Ordering::SeqCst);
        if self.inner.parked_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .inner
                .park_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.inner.start_cv.notify_all();
        }

        let caller_result = catch_unwind(AssertUnwindSafe(|| task(0)));
        wait_workers(&self.inner);

        // SAFETY: todos os workers já concluíram (`remaining == 0`).
        unsafe {
            *self.inner.job.get() = None;
        }
        let worker_panic = if self.inner.panic_flag.load(Ordering::Acquire) {
            let mut panic = self
                .inner
                .panic_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            panic.take()
        } else {
            None
        };
        if let Err(payload) = caller_result {
            resume_unwind(payload);
        }
        if let Some(payload) = worker_panic {
            resume_unwind(payload);
        }
    }
}

/// Espera os workers zerarem `remaining`: gira primeiro e dorme só se atrasar.
fn wait_workers(inner: &Inner) {
    if inner.remaining.load(Ordering::Acquire) == 0 {
        return;
    }
    let spin_start = Instant::now();
    let mut spins = 0u32;
    while inner.remaining.load(Ordering::Acquire) > 0 {
        std::hint::spin_loop();
        spins = spins.wrapping_add(1);
        if spins & 0x3FF == 0 && spin_start.elapsed() >= SPIN_DURATION {
            break;
        }
    }
    if inner.remaining.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = inner
        .done_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    inner.caller_waiting.store(true, Ordering::SeqCst);
    while inner.remaining.load(Ordering::SeqCst) > 0 {
        guard = inner
            .done_cv
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    inner.caller_waiting.store(false, Ordering::Release);
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self
                .inner
                .park_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.inner.start_cv.notify_all();
        }
        {
            let _guard = self
                .inner
                .done_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.inner.done_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Laço de um worker: gira em atômicos, dorme só após ociosidade e executa o job.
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
            let mut guard = inner
                .park_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.parked_workers.fetch_add(1, Ordering::SeqCst);
            while inner.generation.load(Ordering::SeqCst) == seen
                && !inner.shutdown.load(Ordering::SeqCst)
            {
                let (next_guard, timeout) = inner
                    .start_cv
                    .wait_timeout(guard, PARK_TIMEOUT)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard = next_guard;
                if timeout.timed_out() {
                    break;
                }
            }
            inner.parked_workers.fetch_sub(1, Ordering::Release);
            drop(guard);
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
        // SAFETY: `generation > seen` (`Acquire`/`SeqCst`) garante que `job`
        // foi publicado pelo chamador e permanece válido até `remaining` zerar.
        let Some(job) = (unsafe { *inner.job.get() }) else {
            continue;
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: a closure do chamador está viva até o decremento abaixo.
            unsafe { (job.call)(job.data, index) }
        }));
        if let Err(payload) = result {
            let mut panic = inner
                .panic_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if panic.is_none() {
                *panic = Some(payload);
                inner.panic_flag.store(true, Ordering::Release);
            }
        }
        if inner.remaining.fetch_sub(1, Ordering::SeqCst) == 1
            && inner.caller_waiting.load(Ordering::SeqCst)
        {
            let _guard = inner
                .done_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.done_cv.notify_all();
        }
    }
}

#[cfg(test)]
#[path = "pool_tests.rs"]
mod tests;
