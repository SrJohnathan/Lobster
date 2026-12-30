//! Contratos neutros de backend, buffers, alocação e execução de operações e grafos.
//!
//! Define as interfaces que os crates de backend (`lobster-core-cpu`,
//! `lobster-core-wgpu`) implementam, sem conter kernels específicos de qualquer
//! backend concreto. As operações deste estágio cobrem um transformer Llama em
//! modo escalar e prefill em lote: produto matriz-vetor/matriz-matriz, RMSNorm,
//! RoPE, atenção com KV cache, SwiGLU, soma residual e embedding (individual e
//! em lote).

mod attention;
mod elementwise;
mod error;
mod mat_mul_id;
mod plan;

use lobster_core_tensor::Tensor;

pub use error::BackendError;
pub use mat_mul_id::fallback as mat_mul_id_fallback;
pub use plan::{DevicePlan, DeviceTensorId};

/// Convenção de pareamento do RoPE.
///
/// O ggml/llama.cpp usa [`Normal`](Self::Normal) para a arquitetura Llama
/// (`GGML_ROPE_TYPE_NORMAL`: pares consecutivos `(2i, 2i + 1)`) e
/// [`Neox`](Self::Neox) para arquiteturas como GPT-NeoX e Qwen
/// (`GGML_ROPE_TYPE_NEOX`: pares `(i, i + rope_dim/2)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RopeType {
    /// Pares consecutivos `(2i, 2i + 1)` dentro de `rope_dim`.
    Normal,
    /// Pares separados `(i, i + rope_dim/2)` dentro de `rope_dim`.
    Neox,
}

/// Uso de memória de dispositivo reportado por um backend.
///
/// `allocated_bytes` conta a memória efetivamente alocada no dispositivo
/// (por exemplo, `vkAllocateMemory`); `live_buffer_bytes` conta a soma lógica
/// dos buffers vivos, incluindo pools. Backends sem rastreamento retornam
/// `None` em [`Backend::device_memory_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceMemoryStats {
    /// Bytes de memória de dispositivo efetivamente alocados e vivos.
    pub allocated_bytes: u64,
    /// Pico de `allocated_bytes` desde o último reset.
    pub peak_allocated_bytes: u64,
    /// Bytes lógicos dos buffers de dispositivo vivos (inclui pools).
    pub live_buffer_bytes: u64,
    /// Pico de `live_buffer_bytes` desde o último reset.
    pub peak_live_buffer_bytes: u64,
}

/// Parâmetros de uma aplicação de RoPE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeParams {
    /// Posição do token na sequência.
    pub position: usize,
    /// Quantidade de cabeças no tensor de entrada.
    pub n_heads: usize,
    /// Dimensão de cada cabeça.
    pub head_dim: usize,
    /// Dimensões rotacionadas por cabeça (par, maior que zero, no máximo `head_dim`).
    pub rope_dim: usize,
    /// Base de frequência (`rope.freq_base`).
    pub freq_base: f32,
    /// Convenção de pareamento dos canais rotacionados.
    pub rope_type: RopeType,
}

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
pub trait Backend: Send + Sync {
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

    /// Executa produtos matriz-vetor que compartilham a mesma entrada.
    ///
    /// Cada par contém o peso e sua saída, com os contratos de [`Self::mat_vec`].
    /// A implementação padrão executa os produtos em sequência. Retorna o
    /// primeiro erro encontrado, podendo ter escrito saídas anteriores.
    fn mat_vec_group(
        &self,
        input: &Tensor,
        products: &mut [(&Tensor, &mut Tensor)],
    ) -> Result<(), BackendError> {
        for (weight, output) in products {
            self.mat_vec(weight, input, output)?;
        }
        Ok(())
    }

    /// Executa produtos matriz-vetor com uma entrada própria por produto.
    ///
    /// Cada item contém o peso, a entrada e a saída, com os contratos de
    /// [`Self::mat_vec`]. Serve para agrupar projeções independentes (como os
    /// especialistas `down` de um MoE) num único despacho do backend. A
    /// implementação padrão executa os produtos em sequência. Retorna o
    /// primeiro erro encontrado, podendo ter escrito saídas anteriores.
    fn mat_vec_many(
        &self,
        products: &mut [(&Tensor, &Tensor, &mut Tensor)],
    ) -> Result<(), BackendError> {
        for (weight, input, output) in products {
            self.mat_vec(weight, input, output)?;
        }
        Ok(())
    }

    /// Executa produtos matriz-matriz escolhendo o peso por linha de saída.
    ///
    /// - `weights`: lista de pesos `[linhas, colunas]` de mesma forma;
    /// - `input`: rank 2, forma `[n_linhas_entrada, colunas]`;
    /// - `row_map` e `ids`: mesmo tamanho `n_saida`, escolhendo a linha de
    ///   `input` e o peso de `weights` de cada linha de saída;
    /// - `output`: rank 2, forma `[n_saida, linhas]`.
    ///
    /// Para cada atribuição `i`, escreve
    /// `output[i] = weights[ids[i]] * input[row_map[i]]`. Serve ao MoE em lote
    /// sem gather por especialista: `gate`/`up` usam `row_map` para os tokens
    /// originais e `down` usa o mapeamento identidade sobre as ativações.
    /// A implementação padrão agrupa por especialista e chama [`Self::mat_mul`].
    ///
    /// # Errors
    ///
    /// Retorna erro de forma, parâmetro ou tipo conforme a validação.
    fn mat_mul_id(
        &self,
        weights: &[Tensor],
        input: &Tensor,
        row_map: &[usize],
        ids: &[usize],
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        mat_mul_id::fallback(self, weights, input, row_map, ids, output)
    }

    /// Executa produtos matriz-matriz que compartilham a mesma entrada em lote.
    ///
    /// Cada par contém o peso e a saída, com os contratos de [`Self::mat_mul`].
    /// A implementação padrão executa os produtos em sequência. Retorna o
    /// primeiro erro encontrado, podendo ter escrito saídas anteriores.
    fn mat_mul_group(
        &self,
        input: &Tensor,
        products: &mut [(&Tensor, &mut Tensor)],
    ) -> Result<(), BackendError> {
        for (weight, output) in products {
            self.mat_mul(weight, input, output)?;
        }
        Ok(())
    }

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

    /// RoPE aplicado no lugar sobre `input`.
    ///
    /// `input` tem forma `[n_heads, head_dim]` e é tratado como uma cabeça por
    /// linha. Para cada cabeça, `rope_dim` dimensões são rotacionadas em
    /// `rope_dim/2` pares; o par `i` gira pelo ângulo
    /// `posicao * freq_base^(-2i/rope_dim)`. Em [`RopeType::Normal`] os pares
    /// são `(2i, 2i + 1)`; em [`RopeType::Neox`] são `(i, i + rope_dim/2)`.
    /// Dimensões além de `rope_dim` ficam inalteradas. `rope_dim` precisa ser
    /// par, maior que zero e menor ou igual a `head_dim`.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma ou parâmetro conforme a validação.
    fn rope(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError>;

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

    /// Atenção causal com query única e janela deslizante opcional.
    ///
    /// Mesmo contrato de [`attention`](Self::attention), mas somente as
    /// `window` posições mais recentes (ou todas, quando `None`) participam do
    /// softmax. `window == Some(0)` é inválido. A implementação padrão é
    /// escalar sobre tensores densos no host; backends podem sobrescrever com
    /// kernels próprios.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    #[allow(clippy::too_many_arguments)]
    fn attention_windowed(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        seq_len: usize,
        window: Option<usize>,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        attention::attention_windowed(query, keys, values, seq_len, window, scale, output)
    }

    /// SwiGLU elemento a elemento: `output[i] = silu(gate[i]) * up[i]`.
    ///
    /// `silu(x) = x / (1 + exp(-x))`. Os três tensores têm a mesma forma.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank ou forma conforme a validação.
    fn swiglu(&self, gate: &Tensor, up: &Tensor, output: &mut Tensor) -> Result<(), BackendError>;

    /// GELU-mul elemento a elemento: `output[i] = gelu(gate[i]) * up[i]`.
    ///
    /// Usa a aproximação tanh de GELU do ggml
    /// (`0.5 * x * (1 + tanh(0.7978846 * x * (1 + 0.044715 * x^2)))`). Os três
    /// tensores têm a mesma forma. A implementação padrão é escalar no host;
    /// backends podem sobrescrever com kernel próprio.
    ///
    /// # Errors
    ///
    /// Retorna erro de forma ou tipo conforme a validação.
    fn gelu_mul(
        &self,
        gate: &Tensor,
        up: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        elementwise::gelu_mul(gate, up, output)
    }

    /// Soma elemento a elemento `output[i] = a[i] + b[i]`.
    ///
    /// Os três tensores têm a mesma forma.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank ou forma conforme a validação.
    fn add(&self, a: &Tensor, b: &Tensor, output: &mut Tensor) -> Result<(), BackendError>;

    /// Soma um viés vetorial a cada linha de `input`, no lugar.
    ///
    /// - `input`: rank 1, forma `[linhas]`, ou rank 2, forma `[lote, linhas]`;
    /// - `bias`: rank 1, forma `[linhas]`;
    /// - ambos densos (F32/F16).
    ///
    /// Cada linha recebe `input[..., i] += bias[i]`. Usado por arquiteturas
    /// como Qwen2, que têm viés nas projeções Q/K/V.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    fn add_bias_in_place(&self, input: &mut Tensor, bias: &Tensor) -> Result<(), BackendError>;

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

    /// Produto matriz-matriz em lote `output[t] = weight * input[t]`.
    ///
    /// - `weight`: rank 2, forma `[linhas, colunas]`, denso ou quantizado
    ///   (com `colunas` múltiplo dos valores por bloco);
    /// - `input`: rank 2, forma `[lote, colunas]`, denso (F32/F16);
    /// - `output`: rank 2, forma `[lote, linhas]`, denso (F32/F16).
    ///
    /// O resultado deve ser numericamente equivalente a chamar
    /// [`mat_vec`](Self::mat_vec) para cada token do lote.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    fn mat_mul(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError>;

    /// Produto matriz-matriz sem cache persistente de pesos.
    ///
    /// Mesmo contrato de [`mat_mul`](Self::mat_mul), mas para pesos usados
    /// poucas vezes (como o encoder visual): backends com cache de pesos
    /// devem evitar manter esses pesos no dispositivo depois da operação. A
    /// implementação padrão delega a `mat_mul`.
    ///
    /// # Errors
    ///
    /// Retorna os mesmos erros de [`mat_mul`](Self::mat_mul).
    fn mat_mul_transient(
        &self,
        weight: &Tensor,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        self.mat_mul(weight, input, output)
    }

    /// Copia as linhas `tokens` da tabela de embedding para `output`.
    ///
    /// - `table`: rank 2, forma `[vocab, embedding_dim]`, densa ou quantizada;
    /// - `tokens`: pelo menos um índice, todos menores que `vocab`;
    /// - `output`: rank 2, forma `[tokens.len(), embedding_dim]`, denso.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    fn embedding_batch(
        &self,
        table: &Tensor,
        tokens: &[u32],
        output: &mut Tensor,
    ) -> Result<(), BackendError>;

    /// RMSNorm linha a linha para um lote de tokens.
    ///
    /// - `input`, `output`: rank 2, forma `[lote, n]`, densos;
    /// - `weight`: rank 1, forma `[n]`, denso;
    /// - `epsilon`: valor finito maior que zero.
    ///
    /// Cada linha é normalizada de forma independente, como em
    /// [`rms_norm`](Self::rms_norm).
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    fn rms_norm_batch(
        &self,
        input: &Tensor,
        weight: &Tensor,
        epsilon: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError>;

    /// RoPE aplicado no lugar a um lote de tokens.
    ///
    /// `input` tem forma `[lote, n_heads, head_dim]`; o token `t` é rotacionado
    /// como em [`rope`](Self::rope) na posição `params.position + t`.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    fn rope_batch(&self, input: &mut Tensor, params: RopeParams) -> Result<(), BackendError>;

    /// Atenção causal em lote sobre um KV cache já preenchido.
    ///
    /// - `query` e `output`: forma `[lote, n_heads, head_dim]`;
    /// - `keys` e `values`: forma `[n_kv, capacity, head_dim]`;
    /// - o token `t` atende às posições `0..start_position + t + 1`, com as
    ///   mesmas regras de GQA/MQA e softmax de [`attention`](Self::attention).
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    fn attention_batch(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        start_position: usize,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError>;

    /// Atenção causal em lote com janela deslizante opcional.
    ///
    /// Mesmo contrato de [`attention_batch`](Self::attention_batch): o token
    /// `t` atende às posições `0..start_position + t + 1`, limitadas às
    /// `window` mais recentes quando informada (`Some(0)` é inválido). A
    /// implementação padrão é escalar no host; backends podem sobrescrever.
    ///
    /// # Errors
    ///
    /// Retorna erro de rank, forma, parâmetro ou tipo conforme a validação.
    #[allow(clippy::too_many_arguments)]
    fn attention_batch_windowed(
        &self,
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        start_position: usize,
        window: Option<usize>,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<(), BackendError> {
        attention::attention_batch_windowed(
            query,
            keys,
            values,
            start_position,
            window,
            scale,
            output,
        )
    }

    /// Inicia um plano de execução com tensores residentes no dispositivo.
    ///
    /// Backends que ainda não implementam execução em lote retornam `Ok(None)`
    /// e o chamador deve usar os métodos síncronos deste contrato. Quando o
    /// plano é retornado, as operações do modelo são registradas e executadas
    /// com uma única sincronização em [`DevicePlan::commit`]. Enquanto o plano
    /// existir, o backend pode mantê-lo exclusivo; o chamador deve destruir o
    /// plano antes de chamar outras operações do backend.
    ///
    /// # Errors
    ///
    /// Retorna erro de inicialização do backend ou de recursos do dispositivo.
    fn begin_device_plan(&self) -> Result<Option<Box<dyn DevicePlan + '_>>, BackendError> {
        Ok(None)
    }

    /// Pré-carrega pesos somente leitura no backend, quando suportado.
    ///
    /// Backends com cache de pesos podem usar esta chamada para enviar os
    /// pesos em lote durante a carga do modelo, evitando uploads individuais
    /// no primeiro forward. A implementação padrão não faz nada.
    ///
    /// # Errors
    ///
    /// Retorna erro de alocação, transferência ou limite do dispositivo.
    fn preload_weights(&self, _weights: &[&Tensor]) -> Result<(), BackendError> {
        Ok(())
    }

    /// Prepara matrizes usadas por [`mat_vec`](Self::mat_vec) e
    /// [`mat_mul`](Self::mat_mul) durante a carga do modelo, quando suportado.
    ///
    /// A implementação padrão não faz nada. O backend CPU usa esta chamada
    /// para repackar pesos Q4_K/Q6_K/Q8_0 em layouts internos durante a carga;
    /// depois dela o conjunto de pesos preparados fica fechado (pesos fora da
    /// lista seguem no kernel original, sem preparo tardio durante a
    /// inferência). O chamador não deve assumir que a forma dos tensores foi
    /// alterada.
    ///
    /// # Errors
    ///
    /// Retorna erro de alocação ou limite do backend ao preparar os pesos.
    fn preload_linear_weights(&self, _weights: &[&Tensor]) -> Result<(), BackendError> {
        Ok(())
    }

    /// Estatísticas de memória de dispositivo, quando o backend as rastreia.
    ///
    /// A implementação padrão retorna `None` (backend sem contador de
    /// alocação de dispositivo, como o CPU).
    fn device_memory_stats(&self) -> Option<DeviceMemoryStats> {
        None
    }

    /// Reinicia os picos de memória de dispositivo para o uso atual.
    ///
    /// A implementação padrão não faz nada. Serve para medir o consumo de uma
    /// etapa específica (como o encoder visual) sem interferir no total.
    fn reset_device_memory_peak(&self) {}
}
