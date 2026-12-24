//! Contratos neutros de backend, buffers, alocação e execução de operações e grafos.
//!
//! Define as interfaces que os crates de backend (`lobster-core-cpu`,
//! `lobster-core-wgpu`) implementam, sem conter kernels específicos de qualquer
//! backend concreto. As operações deste estágio são as necessárias para um
//! transformer Llama em modo escalar: produto matriz-vetor, RMSNorm, RoPE,
//! atenção com KV cache, SwiGLU, soma residual e embedding.

mod error;

use lobster_core_tensor::Tensor;

pub use error::BackendError;

/// Contrato de execução de operações tensoriais.
///
/// Os métodos recebem tensores já alocados pelo chamador e escrevem o resultado
/// em `output`, que precisa ter a forma esperada. Implementações devem validar
/// formas, ranks e parâmetros antes de escrever em `output`, retornando
/// [`BackendError`] sem panic para entradas inválidas.
///
/// Todos os tipos F32 e F16 são aceitos em qualquer operando denso; o
/// acumulador é sempre `f32` e o resultado é convertido para o tipo de `output`.
/// Operações de peso ([`mat_vec`](Self::mat_vec) e
/// [`embedding`](Self::embedding)) aceitam também pesos quantizados (`Q8_0`,
/// `Q4_0`, `Q4_K` e `Q6_K`), consumidos diretamente em blocos; as demais
/// operações exigem tensores densos e retornam [`BackendError::UnsupportedDType`]
/// para tensores quantizados.
pub trait Backend {
    /// Produto matriz-vetor `output = weight * input`.
    ///
    /// - `weight`: rank 2, forma `[linhas, colunas]`, row-major; aceita F32,
    ///   F16 ou formato quantizado com `colunas` múltiplo dos valores por bloco;
    /// - `input`: rank 1, forma `[colunas]`, denso (F32/F16);
    /// - `output`: rank 1, forma `[linhas]`, denso (F32/F16).
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    fn mat_vec(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError>;

    /// RMSNorm: `output[i] = input[i] * weight[i] / sqrt(mean(input^2) + epsilon)`.
    ///
    /// - `input`, `weight`, `output`: rank 1, mesma forma `[n]`;
    /// - `epsilon`: valor finito maior que zero.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma ou parâmetro conforme a validação.
    fn rms_norm(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError>;

    /// RoPE estilo Neox aplicado no lugar sobre `input`.
    ///
    /// `input` tem forma `[n_heads, head_dim]` e é tratado como uma cabeça por
    /// linha. Para cada cabeça, os pares `(i, i + rope_dim/2)` giram por
    /// `posicao * freq_base^(-2i/rope_dim)`, para `i` em `0..rope_dim/2`;
    /// dimensões além de `rope_dim` ficam inalteradas. `rope_dim` precisa ser
    /// par, maior que zero e menor ou igual a `head_dim`.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma ou parâmetro conforme a validação.
    fn rope(
        &self,
        input: &mut Tensor,
        position: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        freq_base: f32,
    ) -> Result<(), BackendError>;

    /// Atenção com query única sobre um KV cache já preenchido.
    ///
    /// - `query`: forma `[n_heads, head_dim]`;
    /// - `keys` e `values`: forma `[n_kv, capacity, head_dim]`, com as posições
    ///   válidas em `0..seq_len` de cada cabeça;
    /// - `output`: forma `[n_heads, head_dim]`.
    ///
    /// `n_heads` precisa ser múltiplo de `n_kv` (GQA/MQA): a cabeça `h` usa a
    /// cabeça KV `h / (n_heads / n_kv)`. As pontuações são
    /// `dot(query[h], key[kv, t]) * scale`, normalizadas por softmax sobre
    /// `0..seq_len`, e a saída é a soma ponderada de `values`.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma ou parâmetro conforme a validação.
    fn attention(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        seq_len: usize,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError>;

    /// SwiGLU elemento a elemento: `output[i] = silu(gate[i]) * up[i]`.
    ///
    /// `silu(x) = x / (1 + exp(-x))`. Os três tensores têm a mesma forma.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank ou forma conforme a validação.
    fn swiglu(&self, gate: &Tensor, up: &Tensor, output: &mut Tensor) -> Result<(), BackendError>;

    /// Soma elemento a elemento `output[i] = a[i] + b[i]`.
    ///
    /// Os três tensores têm a mesma forma.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank ou forma conforme a validação.
    fn add(&self, a: &Tensor, b: &Tensor, output: &mut Tensor) -> Result<(), BackendError>;

    /// Copia a linha `token` da tabela de embedding para `output`.
    ///
    /// - `table`: rank 2, forma `[vocab, embedding_dim]`, densa ou quantizada
    ///   (com `embedding_dim` múltiplo dos valores por bloco);
    /// - `output`: rank 1, forma `[embedding_dim]`, denso (F32/F16);
    /// - `token`: índice menor que `vocab`.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    fn embedding(
        &self,
        table: &Tensor,
        token: usize,
        output: &mut Tensor,
    ) -> Result<(), BackendError>;
}
