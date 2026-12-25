//! Espera na barreira e ciclo de vida dos workers do pool.

use super::*;

/// Espera os workers zerarem `remaining`: gira primeiro e dorme só se atrasar.
pub(super) fn wait_workers(inner: &Inner) {
    if inner.remaining.load(Ordering::Acquire) == 0 {
        return;
    }
    let spin_start = Instant::now();
    let mut spins = 0u32;
    while inner.remaining.load(Ordering::Acquire) > 0 {
        std::hint::spin_loop();
        spins = spins.wrapping_add(1);
        if spins & 0x3FF == 0 && spin_start.elapsed() >= CALLER_SPIN_DURATION {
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

/// Laço de um worker: gira em atômicos, dorme só após ociosidade e executa o job.
pub(super) fn worker_loop(inner: Arc<Inner>, index: usize) {
    let mut seen = 0usize;
    let mut idle_since = None;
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
                if (inner.spin_duration.is_zero() || spins & 0x3FF == 0)
                    && spin_start.elapsed() >= inner.spin_duration
                {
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
        let work_start = inner
            .profile
            .as_ref()
            .map(|profile| profile.start(index, idle_since.take()));
        let result = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: a closure do chamador está viva até o decremento abaixo.
            unsafe { (job.call)(job.data, index) }
        }));
        if let (Some(profile), Some(start)) = (&inner.profile, work_start) {
            profile.finish(index, start);
            idle_since = Some(Instant::now());
        }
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
