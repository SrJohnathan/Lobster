//! Instrumentação opcional do tempo de trabalho e espera por worker.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Default)]
struct WorkerStats {
    work: AtomicU64,
    idle: AtomicU64,
    barrier: AtomicU64,
    slack: AtomicU64,
    last_finish: AtomicU64,
    jobs: AtomicU64,
}

pub(super) struct Profile {
    origin: Instant,
    workers: Vec<WorkerStats>,
}

impl Profile {
    // A medição é opt-in para evitar chamadas ao relógio no caminho normal.
    pub(super) fn from_env(threads: usize) -> Option<Self> {
        (std::env::var_os("LOBSTER_POOL_PROFILE").as_deref() == Some(std::ffi::OsStr::new("1")))
            .then(|| Self {
                origin: Instant::now(),
                workers: (0..threads).map(|_| WorkerStats::default()).collect(),
            })
    }

    // Conta o tempo de parede dentro da tarefa e entre tarefas.
    pub(super) fn start(&self, worker: usize, idle_since: Option<Instant>) -> Instant {
        if let Some(start) = idle_since {
            add(&self.workers[worker].idle, start);
        }
        Instant::now()
    }

    // O trabalho inclui a execução da closure, inclusive eventual preempção.
    pub(super) fn finish(&self, worker: usize, start: Instant) {
        add(&self.workers[worker].work, start);
        let now = u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.workers[worker]
            .last_finish
            .store(now, Ordering::Relaxed);
        self.workers[worker].jobs.fetch_add(1, Ordering::Relaxed);
    }

    // O último término define quanto cada worker ficou à frente da barreira.
    // Workers não esperam explicitamente nessa barreira.
    pub(super) fn complete_generation(&self) {
        let last = self
            .workers
            .iter()
            .map(|worker| worker.last_finish.load(Ordering::Relaxed))
            .max()
            .unwrap_or(0);
        for worker in &self.workers {
            let finish = worker.last_finish.load(Ordering::Relaxed);
            worker
                .slack
                .fetch_add(last.saturating_sub(finish), Ordering::Relaxed);
        }
    }

    // Apenas o chamador aguarda explicitamente a barreira de conclusão.
    pub(super) fn barrier(&self, start: Instant) {
        add(&self.workers[0].barrier, start);
    }

    // Os workers já foram encerrados quando o relatório é emitido.
    pub(super) fn report(&self) {
        for (index, stats) in self.workers.iter().enumerate() {
            eprintln!(
                "LOBSTER_POOL_PROFILE worker={index} jobs={} work_ns={} idle_ns={} barrier_ns={} slack_ns={}",
                stats.jobs.load(Ordering::Relaxed),
                stats.work.load(Ordering::Relaxed),
                stats.idle.load(Ordering::Relaxed),
                stats.barrier.load(Ordering::Relaxed),
                stats.slack.load(Ordering::Relaxed),
            );
        }
    }
}

// Saturação evita truncar durações excepcionalmente longas.
fn add(counter: &AtomicU64, start: Instant) {
    let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    counter.fetch_add(nanos, Ordering::Relaxed);
}
