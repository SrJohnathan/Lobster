use super::*;
use std::sync::Barrier;
use std::sync::atomic::AtomicUsize;

#[test]
fn spin_padrao_so_liga_com_cpus_ociosas() {
    assert_eq!(default_spin(4, 16), Duration::from_micros(2_000));
    assert_eq!(default_spin(2, 8), Duration::from_micros(2_000));
    assert_eq!(default_spin(6, 16), Duration::ZERO);
    assert_eq!(default_spin(16, 16), Duration::ZERO);
    assert_eq!(default_spin(4, 8), Duration::ZERO);
    assert_eq!(default_spin(1, 1), Duration::ZERO);
}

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

#[test]
fn acorda_workers_apos_dormirem_e_suporta_muitos_despachos() {
    let pool = SpinPool::new(4).expect("pool");
    // Aguarda além da janela de spin padrão para exercitar a retomada.
    thread::sleep(Duration::from_millis(10));
    let total = AtomicUsize::new(0);
    for _ in 0..200 {
        pool.execute(|_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
    }
    assert_eq!(total.load(Ordering::Relaxed), 800);
}

#[test]
fn divisao_fixa_e_dinamica_cobrem_cada_indice_uma_vez() {
    let mut pool = SpinPool::new(6).expect("pool");
    for dynamic in [false, true] {
        pool.dynamic = dynamic;
        for total in [0, 1, 5, 6, 7, 127, 1025] {
            let counts: Vec<_> = (0..total).map(|_| AtomicUsize::new(0)).collect();
            pool.for_each_range(total, |range| {
                for index in range {
                    counts[index].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(
                counts
                    .iter()
                    .all(|count| count.load(Ordering::Relaxed) == 1)
            );
        }
    }
}
