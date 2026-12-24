//! Ponteiro compartilhado para escrita em posições disjuntas pelos workers.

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
