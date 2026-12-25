//! Executor mínimo para futuros do WGPU que não dependem de runtime externo.
//!
//! Apenas operações de inicialização (`request_device` e `pop_error_scope`)
//! usam futuros nativos do WGPU. Este módulo evita adicionar uma crate de
//! runtime assíncrono ao motor.

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

/// Acorda a thread que aguarda no `park` quando o futuro fica pronto.
struct ThreadWaker(std::thread::Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Executa um futuro até o fim, estacionando a thread enquanto houver espera.
///
/// O `unpark` deixa um sinal pendente, portanto um despertar entre o `poll` e o
/// `park` não é perdido. Só deve ser usado em futuros que não bloqueiam a fila
/// de eventos da plataforma; é o caso das operações nativas de inicialização do
/// WGPU.
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::park(),
        }
    }
}
