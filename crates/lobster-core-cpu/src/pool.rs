//! Pool de threads persistente com barreira atômica e espera ativa curta.
//!
//! No caminho quente de inferência (dezenas de despachos paralelos por token),
//! o chamador e os workers coordenam via variáveis atômicas (`generation`,
//! `remaining`), sem adquirir `Mutex` quando os workers estão girando. Os
//! workers podem girar antes de dormir no `Condvar`, com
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

#[path = "pool_profile.rs"]
mod profile;

#[path = "pool_worker.rs"]
mod worker;
use worker::{wait_workers, worker_loop};

/// Tempo máximo de espera ativa do chamador antes de dormir na barreira.
const CALLER_SPIN_DURATION: Duration = Duration::from_micros(100);
/// Tempo de espera no condvar antes de reavaliar o estado.
const PARK_TIMEOUT: Duration = Duration::from_millis(5);

/// Espera ativa padrão quando `LOBSTER_POOL_SPIN_US` não está definido.
///
/// Girar compensa quando sobram CPUs ociosas entre os despachos (medido no
/// Qwen4 em 4 threads: ~12% no prefill e ~20% no decode). Com muitas threads
/// o spin rouba CPU dos trechos seriais e do próprio despacho (no mesmo host,
/// 2 ms derrubam o decode de ~2,4 para ~1,2 tok/s em 6 threads e para ~0,35
/// em 16), então a regra só gira quando ao menos 3/4 dos processadores
/// lógicos ficam livres.
fn default_spin(threads: usize, logical: usize) -> Duration {
    if threads.saturating_mul(4) <= logical {
        Duration::from_micros(2_000)
    } else {
        Duration::ZERO
    }
}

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
    spin_duration: Duration,
    profile: Option<profile::Profile>,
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
    dynamic: bool,
    max_chunk: usize,
    chunks_per_thread: usize,
    caller_idle: Mutex<Option<Instant>>,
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
        let logical =
            std::thread::available_parallelism().map_or(threads, std::num::NonZeroUsize::get);
        let inner = Arc::new(Inner {
            // `LOBSTER_POOL_SPIN_US` sobrepõe o padrão adaptativo até 10 ms.
            spin_duration: std::env::var("LOBSTER_POOL_SPIN_US")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .map_or_else(
                    || default_spin(threads, logical),
                    |us| Duration::from_micros(us.min(10_000)),
                ),
            profile: profile::Profile::from_env(threads),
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
            dynamic: std::env::var_os("LOBSTER_POOL_SCHEDULE").as_deref()
                != Some(std::ffi::OsStr::new("fixed")),
            max_chunk: std::env::var("LOBSTER_POOL_CHUNK")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(512)
                .clamp(1, 4096),
            chunks_per_thread: std::env::var("LOBSTER_POOL_CHUNKS")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(128)
                .clamp(1, 1024),
            caller_idle: Mutex::new(None),
        })
    }

    /// Número de threads do pool (incluindo o chamador).
    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// Distribui intervalos disjuntos com escalonamento guiado.
    ///
    /// No modo dinâmico, o tamanho do chunk parte de `restante / (4 * threads)`
    /// (streaming longo e eficiente) e decai até `grain` conforme o trabalho
    /// acaba, reduzindo a cauda da barreira. A reserva usa CAS para permitir
    /// chunks de tamanho variável sem `fetch_add`.
    pub(crate) fn for_each_range<F>(&self, total: usize, task: F)
    where
        F: Fn(std::ops::Range<usize>) + Sync,
    {
        let next = AtomicUsize::new(0);
        let fixed = total.div_ceil(self.threads);
        let grain = total
            .div_ceil(self.threads.saturating_mul(self.chunks_per_thread))
            .clamp(1, self.max_chunk);
        let share = self.threads.saturating_mul(4).max(1);
        self.execute(|worker| {
            // Reserva espaço para a última tentativa de cada worker sem wraparound.
            if self.dynamic
                && total
                    .checked_add(grain.saturating_mul(self.threads))
                    .is_some()
            {
                loop {
                    let current = next.load(Ordering::Relaxed);
                    if current >= total {
                        break;
                    }
                    let remaining = total - current;
                    let chunk = (remaining / share).max(grain).min(self.max_chunk);
                    let end = current.saturating_add(chunk).min(total);
                    if next
                        .compare_exchange_weak(current, end, Ordering::Relaxed, Ordering::Relaxed)
                        .is_ok()
                    {
                        task(current..end);
                    }
                }
            } else {
                let start = worker.saturating_mul(fixed).min(total);
                task(start..start.saturating_add(fixed).min(total));
            }
        });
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

        let caller_start = self.inner.profile.as_ref().map(|profile| {
            let mut idle = self
                .caller_idle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            profile.start(0, idle.take())
        });
        let caller_result = catch_unwind(AssertUnwindSafe(|| task(0)));
        if let (Some(profile), Some(start)) = (&self.inner.profile, caller_start) {
            profile.finish(0, start);
        }
        let barrier_start = self.inner.profile.as_ref().map(|_| Instant::now());
        wait_workers(&self.inner);
        if let (Some(profile), Some(start)) = (&self.inner.profile, barrier_start) {
            profile.barrier(start);
            profile.complete_generation();
            *self
                .caller_idle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Instant::now());
        }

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

/// Pool de threads reutilizável para tarefas paralelas no host.
///
/// Reutiliza o mesmo agendador de espera ativa do backend CPU. O chamador
/// conta como um dos trabalhadores; `for_each_range` distribui intervalos
/// disjuntos de índices e só retorna quando todos terminam.
pub struct ThreadPool {
    inner: SpinPool,
}

impl ThreadPool {
    /// Cria um pool com `threads` trabalhadores (mínimo 1; o chamador é um deles).
    ///
    /// # Errors
    ///
    /// Retorna [`BackendError::ThreadPoolFailed`] se uma thread não puder ser
    /// criada.
    pub fn new(threads: usize) -> Result<Self, BackendError> {
        Ok(Self {
            inner: SpinPool::new(threads)?,
        })
    }

    /// Número de threads do pool (inclui o chamador).
    #[must_use]
    pub fn threads(&self) -> usize {
        self.inner.threads()
    }

    /// Executa `task` para intervalos disjuntos que cobrem `0..total`.
    ///
    /// A closure é chamada de várias threads ao mesmo tempo e pode emprestar
    /// dados locais do chamador: a chamada espera todos os intervalos.
    pub fn for_each_range<F>(&self, total: usize, task: F)
    where
        F: Fn(std::ops::Range<usize>) + Sync,
    {
        self.inner.for_each_range(total, task);
    }
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("threads", &self.inner.threads())
            .finish_non_exhaustive()
    }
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
        if let Some(profile) = &self.inner.profile {
            profile.report();
        }
    }
}

#[cfg(test)]
#[path = "pool_tests.rs"]
mod tests;
