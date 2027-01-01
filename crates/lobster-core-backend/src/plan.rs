//! Plano de execução residente no dispositivo.
//!
//! Um plano permite que o modelo encadeie operações usando tensores que
//! permanecem na GPU entre operações, gravando todos os despachos em um único
//! comando e fazendo apenas uma sincronização no final. O contrato é neutro:
//! o modelo não conhece o backend concreto e backends sem suporte retornam
//! `None` em [`Backend::begin_device_plan`](crate::Backend::begin_device_plan).

use lobster_core_tensor::{DType, Shape, Tensor};

use crate::{BackendError, RopeParams};

/// Identificador opaco de um tensor residente no dispositivo de um plano.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceTensorId(u32);

impl DeviceTensorId {
    /// Cria um identificador a partir do índice interno do backend.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Retorna o índice interno usado pelo backend.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Plano de operações executadas sobre tensores residentes no dispositivo.
///
/// As operações são apenas registradas; a execução acontece em
/// [`commit`](Self::commit), que deve ser chamado uma única vez antes de
/// [`read_output`](Self::read_output). Tensores alocados pelo plano continuam
/// válidos até a destruição do plano.
pub trait DevicePlan {
    /// Aloca um tensor residente com forma e tipo informados.
    ///
    /// Backends deste estágio aceitam tensores densos F32; tipos não suportados
    /// retornam [`BackendError::UnsupportedDType`].
    fn alloc(&mut self, shape: Shape, dtype: DType) -> Result<DeviceTensorId, BackendError>;

    /// Altera a forma lógica de um tensor sem mover os dados.
    ///
    /// A quantidade de elementos precisa ser preservada.
    fn reshape(&mut self, tensor: DeviceTensorId, shape: Shape) -> Result<(), BackendError>;

    /// Retorna a forma lógica atual de um tensor residente.
    ///
    /// A implementação padrão retorna erro; backends com plano residente
    /// informam a forma registrada. Usada pelas implementações padrão das
    /// operações fundidas para alocar temporários.
    fn tensor_shape(&self, _tensor: DeviceTensorId) -> Result<Shape, BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "tensor_shape",
            detail: "backend não informa a forma de tensores do plano".to_owned(),
        })
    }

    /// Envia o conteúdo de `source` para um tensor previamente alocado.
    fn upload(&mut self, tensor: DeviceTensorId, source: &Tensor) -> Result<(), BackendError>;

    /// Enfileira uma atualização de bytes em uma região do tensor residente.
    ///
    /// `byte_offset` é relativo ao início do buffer do tensor. Backends devem
    /// validar os limites e podem retornar erro quando o alinhamento solicitado
    /// não puder ser representado pela API de transferência.
    fn upload_region_bytes(
        &mut self,
        _tensor: DeviceTensorId,
        _byte_offset: u64,
        _bytes: &[u8],
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "upload_region_bytes",
            detail: "backend não implementa upload parcial no plano".to_owned(),
        })
    }

    /// Obtém os tensores residentes do cache K/V de uma camada.
    ///
    /// O backend pode manter os buffers persistentes por `cache_id`, evitando
    /// reenviar o cache inteiro a cada forward. Na primeira utilização de uma
    /// camada, o conteúdo de `keys`/`values` é enviado quando `valid_positions`
    /// é maior que zero; nas utilizações seguintes o buffer existente é
    /// reutilizado. Tensores quantizados do host são aceitos e desquantizados
    /// para F32 nesse primeiro envio; os buffers de dispositivo permanecem
    /// densos. Retorna os identificadores de chaves e valores para uso nas
    /// demais operações do plano.
    fn attach_kv_cache(
        &mut self,
        cache_id: u64,
        layer: usize,
        keys: &Tensor,
        values: &Tensor,
        valid_positions: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), BackendError>;

    /// Anexa K/V q4_0 compactados sem desquantizá-los no dispositivo.
    ///
    /// `keys` e `values` devem ter a mesma forma `[n_heads, capacity, head_dim]`;
    /// `valid_positions` indica o prefixo inicial que já contém dados válidos.
    /// Retorna IDs dos buffers persistentes ou erro para forma, dtype ou backend
    /// não suportados.
    fn attach_kv_cache_q4_0(
        &mut self,
        _cache_id: u64,
        _layer: usize,
        keys: &Tensor,
        _values: &Tensor,
        _valid_positions: usize,
    ) -> Result<(DeviceTensorId, DeviceTensorId), BackendError> {
        Err(BackendError::UnsupportedDType {
            op: "device_plan.attach_kv_cache_q4_0",
            dtype: keys.dtype(),
        })
    }

    /// Copia uma linha da tabela de embedding para o tensor `output`.
    fn embedding(
        &mut self,
        table: &Tensor,
        token: usize,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Copia as linhas `tokens` da tabela de embedding para `output`.
    fn embedding_batch(
        &mut self,
        table: &Tensor,
        tokens: &[u32],
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra `output = weight * input` (vetor).
    fn mat_vec(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra `output = weight * input` para peso denso F32 somando na mesma
    /// ordem do kernel AVX2 do CPU (8 acumuladores em FMA com passo 8 e
    /// redução fixa), para que o resultado seja idêntico bit a bit ao caminho
    /// CPU quando o backend oferece o kernel. Usado pelo roteador do MoE, cuja
    /// seleção de especialistas depende de logits exatos.
    ///
    /// A implementação padrão delega para [`mat_vec`](Self::mat_vec).
    fn mat_vec_dense_exact(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        self.mat_vec(weight, input, output)
    }

    /// Registra `output = weight * input` (lote de vetores).
    fn mat_mul(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra produtos matriz-vetor que compartilham a mesma entrada.
    ///
    /// Cada item contém o peso e sua saída. Backends podem executar o grupo
    /// num único despacho (projeções Q/K/V). A implementação padrão executa
    /// [`mat_vec`](Self::mat_vec) em sequência, podendo ter escrito saídas
    /// anteriores quando encontra um erro.
    fn mat_vec_group(
        &mut self,
        input: DeviceTensorId,
        products: &mut [(&Tensor, DeviceTensorId)],
    ) -> Result<(), BackendError> {
        for (weight, output) in products.iter().copied() {
            self.mat_vec(weight, input, output)?;
        }
        Ok(())
    }

    /// Registra produtos matriz-matriz que compartilham a mesma entrada.
    ///
    /// Mesmo contrato de [`mat_vec_group`](Self::mat_vec_group) para lotes,
    /// via [`mat_mul`](Self::mat_mul) na implementação padrão.
    fn mat_mul_group(
        &mut self,
        input: DeviceTensorId,
        products: &mut [(&Tensor, DeviceTensorId)],
    ) -> Result<(), BackendError> {
        for (weight, output) in products.iter().copied() {
            self.mat_mul(weight, input, output)?;
        }
        Ok(())
    }

    /// Registra `output = weight * input + residual` (vetor), com a soma
    /// residual como epílogo do produto.
    ///
    /// `residual` e `output` têm a mesma forma. A implementação padrão
    /// executa o produto e soma elemento a elemento reusando `output` como
    /// segundo operando (cada elemento é lido e escrito uma única vez).
    fn mat_vec_add(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        residual: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        self.mat_vec(weight, input, output)?;
        self.add(output, residual, output)
    }

    /// Registra `output = weight * input + residual` (lote de vetores).
    ///
    /// Mesmo contrato de [`mat_vec_add`](Self::mat_vec_add) para lotes.
    fn mat_mul_add(
        &mut self,
        weight: &Tensor,
        input: DeviceTensorId,
        residual: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        self.mat_mul(weight, input, output)?;
        self.add(output, residual, output)
    }

    /// Registra `output = silu(gate_weight * input) * (up_weight * input)`.
    ///
    /// `gate_weight` e `up_weight` têm a mesma forma `[linhas, colunas]`.
    /// Backends podem fundir os dois produtos e o SwiGLU num despacho. A
    /// implementação padrão materializa o produto de `up` num temporário com
    /// a forma de `output` (ver [`tensor_shape`](Self::tensor_shape)).
    fn mat_vec_swiglu(
        &mut self,
        gate_weight: &Tensor,
        up_weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        let up = self.alloc(self.tensor_shape(output)?, DType::F32)?;
        self.mat_vec(up_weight, input, up)?;
        self.mat_vec(gate_weight, input, output)?;
        self.swiglu(output, up, output)
    }

    /// Registra o SwiGLU fundido sobre produtos em lote.
    ///
    /// Mesmo contrato de [`mat_vec_swiglu`](Self::mat_vec_swiglu) para lotes.
    fn mat_mul_swiglu(
        &mut self,
        gate_weight: &Tensor,
        up_weight: &Tensor,
        input: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        let up = self.alloc(self.tensor_shape(output)?, DType::F32)?;
        self.mat_mul(up_weight, input, up)?;
        self.mat_mul(gate_weight, input, output)?;
        self.swiglu(output, up, output)
    }

    /// Registra RMSNorm de um vetor.
    fn rms_norm(
        &mut self,
        input: DeviceTensorId,
        weight: &Tensor,
        epsilon: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra RMSNorm linha a linha de um lote.
    fn rms_norm_batch(
        &mut self,
        input: DeviceTensorId,
        weight: &Tensor,
        epsilon: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra RoPE no lugar sobre um vetor de cabeças.
    fn rope(&mut self, input: DeviceTensorId, params: RopeParams) -> Result<(), BackendError>;

    /// Registra RoPE no lugar sobre um lote de tokens.
    fn rope_batch(&mut self, input: DeviceTensorId, params: RopeParams)
    -> Result<(), BackendError>;

    /// Registra RoPE no lugar sobre dois tensores de uma só vez.
    ///
    /// Cada tensor segue o contrato de [`rope`](Self::rope) ou de
    /// [`rope_batch`](Self::rope_batch) conforme sua forma. Backends podem
    /// executar o par num único despacho (query/chave da mesma camada). A
    /// implementação padrão distingue os casos pela forma via
    /// [`tensor_shape`](Self::tensor_shape) e aplica os dois RoPEs.
    fn rope_pair(
        &mut self,
        a: DeviceTensorId,
        params_a: RopeParams,
        b: DeviceTensorId,
        params_b: RopeParams,
    ) -> Result<(), BackendError> {
        match self.tensor_shape(a)?.dims().len() {
            3 => self.rope_batch(a, params_a)?,
            _ => self.rope(a, params_a)?,
        }
        match self.tensor_shape(b)?.dims().len() {
            3 => self.rope_batch(b, params_b),
            _ => self.rope(b, params_b),
        }
    }

    /// Registra SwiGLU elemento a elemento.
    fn swiglu(
        &mut self,
        gate: DeviceTensorId,
        up: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra `output[i] = gelu(gate[i]) * up[i]` (aproximação tanh do ggml).
    ///
    /// `gate`, `up` e `output` têm a mesma forma F32. A implementação padrão
    /// retorna erro; backends com plano residente podem oferecer o kernel.
    fn gelu_mul(
        &mut self,
        _gate: DeviceTensorId,
        _up: DeviceTensorId,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "gelu_mul",
            detail: "backend não implementa gelu_mul no plano".to_owned(),
        })
    }

    /// Registra `output[i] = input[i] * scalar` (escala uniforme).
    ///
    /// A implementação padrão retorna erro; backends com plano residente
    /// podem oferecer o kernel.
    fn scale(
        &mut self,
        _input: DeviceTensorId,
        _scalar: f32,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "scale",
            detail: "backend não implementa scale no plano".to_owned(),
        })
    }

    /// Registra `output[i] = (a[i] + b[i]) * scalar`.
    ///
    /// A implementação padrão delega para [`add`](Self::add) quando
    /// `scalar == 1.0` e retorna erro para outras escalas.
    fn add_scaled(
        &mut self,
        a: DeviceTensorId,
        b: DeviceTensorId,
        scalar: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        if scalar == 1.0 {
            return self.add(a, b, output);
        }
        Err(BackendError::ExecutionFailed {
            op: "add_scaled",
            detail: "backend não implementa escala no plano".to_owned(),
        })
    }

    /// Registra RoPE no lugar com tabela de cossenos/senos residente.
    ///
    /// `input` tem forma `[n_heads, head_dim]` (token único) ou
    /// `[lote, n_heads, head_dim]`; `table` é um tensor F32 do plano com
    /// forma `[lote, head_dim]`, onde cada linha guarda `cos[0..half]` seguido
    /// de `sin[0..half]`, com `half = head_dim / 2`. Os pares girados são
    /// `(i, i + half)` dentro de cada cabeça. Útil para arquiteturas com
    /// fatores de frequência próprios (por exemplo Gemma 4), sem recálculo de
    /// seno/cosseno no shader.
    fn rope_table(
        &mut self,
        _input: DeviceTensorId,
        _table: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "rope_table",
            detail: "backend não implementa RoPE tabular no plano".to_owned(),
        })
    }

    /// Registra soma elemento a elemento.
    fn add(
        &mut self,
        a: DeviceTensorId,
        b: DeviceTensorId,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra a soma de um viés vetorial no lugar.
    fn add_bias_in_place(
        &mut self,
        input: DeviceTensorId,
        bias: &Tensor,
    ) -> Result<(), BackendError>;

    /// Acrescenta `count` posições de K/V ao cache residente.
    ///
    /// `keys` e `values` têm forma `[n_kv, capacity, head_dim]`; `k` e `v`
    /// têm forma `[n_kv, head_dim]` quando `count == 1` ou
    /// `[count, n_kv, head_dim]` caso contrário.
    fn append_kv(
        &mut self,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        k: DeviceTensorId,
        v: DeviceTensorId,
        position: usize,
        count: usize,
    ) -> Result<(), BackendError>;

    /// Registra atenção de uma query sobre o cache residente.
    fn attention(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        seq_len: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra atenção causal em lote sobre o cache residente.
    fn attention_batch(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        start_position: usize,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError>;

    /// Registra atenção de uma query única com janela deslizante opcional.
    ///
    /// Mesmo contrato de [`attention`](Self::attention); quando `window` é
    /// `Some(w)`, apenas as `w` posições mais recentes (incluindo a atual)
    /// participam do softmax. A implementação padrão só aceita `None`.
    #[allow(clippy::too_many_arguments)]
    fn attention_windowed(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        seq_len: usize,
        window: Option<usize>,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        if window.is_some() {
            return Err(BackendError::ExecutionFailed {
                op: "attention_windowed",
                detail: "backend não implementa janela no plano".to_owned(),
            });
        }
        self.attention(query, keys, values, seq_len, scale, output)
    }

    /// Registra atenção causal em lote com janela deslizante opcional.
    ///
    /// Mesmo contrato de [`attention_batch`](Self::attention_batch); quando
    /// `window` é `Some(w)`, cada token atende às `w` posições mais recentes.
    /// A implementação padrão só aceita `None`.
    #[allow(clippy::too_many_arguments)]
    fn attention_batch_windowed(
        &mut self,
        query: DeviceTensorId,
        keys: DeviceTensorId,
        values: DeviceTensorId,
        start_position: usize,
        window: Option<usize>,
        scale: f32,
        output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        if window.is_some() {
            return Err(BackendError::ExecutionFailed {
                op: "attention_batch_windowed",
                detail: "backend não implementa janela no plano".to_owned(),
            });
        }
        self.attention_batch(query, keys, values, start_position, scale, output)
    }

    /// Registra uma cópia de bytes entre dois tensores do dispositivo.
    ///
    /// Offsets e tamanho precisam ser múltiplos de 4 e caber nos buffers.
    fn copy_region(
        &mut self,
        source: DeviceTensorId,
        source_offset_bytes: usize,
        target: DeviceTensorId,
        target_offset_bytes: usize,
        size_bytes: usize,
    ) -> Result<(), BackendError>;

    /// Registra uma cópia de linhas com passo entre dois tensores do dispositivo.
    ///
    /// A linha `r` (`0..rows`) é lida de `source` em
    /// `source_offset_bytes + r * source_stride_bytes` e gravada em `target`
    /// em `target_offset_bytes + r * row_bytes`. Offsets, passos e tamanho de
    /// linha precisam ser múltiplos de 4 e caber nos buffers. A implementação
    /// padrão emite uma [`copy_region`](Self::copy_region) por linha.
    #[allow(clippy::too_many_arguments)]
    fn copy_rows(
        &mut self,
        source: DeviceTensorId,
        source_offset_bytes: usize,
        source_stride_bytes: usize,
        target: DeviceTensorId,
        target_offset_bytes: usize,
        row_bytes: usize,
        rows: usize,
    ) -> Result<(), BackendError> {
        for row in 0..rows {
            self.copy_region(
                source,
                source_offset_bytes + row * source_stride_bytes,
                target,
                target_offset_bytes + row * row_bytes,
                row_bytes,
            )?;
        }
        Ok(())
    }

    /// Registra o argmax por linha de `input` `[linhas, colunas]` F32 em
    /// `output` `[linhas, 2]` F32, gravando `(índice, valor)` por linha.
    ///
    /// Ignora `NaN` e, em empates, mantém o menor índice (o mesmo critério do
    /// argmax greedy do runtime) sobre os valores recebidos. A implementação
    /// padrão retorna erro; backends com plano residente podem oferecer o
    /// kernel para evitar trazer o vetor inteiro de logits ao host.
    fn argmax_rows(
        &mut self,
        _input: DeviceTensorId,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "argmax_rows",
            detail: "backend não calcula argmax no plano".to_owned(),
        })
    }

    /// Marca um tensor para leitura pelo host após [`commit`](Self::commit).
    fn request_readback(&mut self, tensor: DeviceTensorId) -> Result<(), BackendError>;

    /// Grava e submete todas as operações do plano em uma única submissão.
    fn commit(&mut self) -> Result<(), BackendError>;

    /// Lê um tensor marcado com [`request_readback`](Self::request_readback).
    ///
    /// Só pode ser chamado após [`commit`](Self::commit); `output` precisa ser
    /// denso e ter a mesma quantidade de elementos do tensor lido.
    fn read_output(
        &mut self,
        tensor: DeviceTensorId,
        output: &mut Tensor,
    ) -> Result<(), BackendError>;

    /// Registra RMSNorm por grupo com gama própria por grupo.
    ///
    /// `input` e `output` têm forma `[grupos, group_size]`; `weight` tem
    /// `grupos * group_size` gamas F32 no layout por grupo (o grupo `r` usa
    /// `weight[r * group_size .. (r + 1) * group_size]`). A implementação
    /// padrão retorna erro.
    fn rms_norm_grouped(
        &mut self,
        _input: DeviceTensorId,
        _weight: &Tensor,
        _group_size: usize,
        _epsilon: f32,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "rms_norm_grouped",
            detail: "backend não implementa RMSNorm agrupada no plano".to_owned(),
        })
    }

    /// Registra a mistura com gate sigmoide:
    /// `output[g] = scale * sum_s xn[s * width + g] * sigmoid(gate[s * width + g])`.
    ///
    /// `xn` e `gate` têm `streams * width` valores; `output` tem `width`.
    fn hc_sigmoid_mix(
        &mut self,
        _xn: DeviceTensorId,
        _gate: DeviceTensorId,
        _streams: usize,
        _width: usize,
        _scale: f32,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "hc_sigmoid_mix",
            detail: "backend não implementa mistura com gate no plano".to_owned(),
        })
    }

    /// Como [`hc_sigmoid_mix`](Self::hc_sigmoid_mix), mas para `batch`
    /// tokens: `xn`/`gate` têm `batch * streams * width` valores (um bloco
    /// de `streams * width` por token) e `output` tem `batch * width`.
    /// A soma por token segue a mesma ordem de
    /// [`hc_sigmoid_mix`](Self::hc_sigmoid_mix). A implementação padrão
    /// retorna erro.
    #[allow(clippy::too_many_arguments)]
    fn hc_sigmoid_mix_batch(
        &mut self,
        _xn: DeviceTensorId,
        _gate: DeviceTensorId,
        _batch: usize,
        _streams: usize,
        _width: usize,
        _scale: f32,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "hc_sigmoid_mix_batch",
            detail: "backend não implementa mistura com gate em lote no plano".to_owned(),
        })
    }

    /// Registra o combine no lugar:
    /// `residual[s * width + g] += block[g] * 2 * sigmoid(inject[s])`.
    ///
    /// `residual` tem `inject.len() * width` valores; `block` tem `width`.
    fn hc_combine(
        &mut self,
        _residual: DeviceTensorId,
        _block: DeviceTensorId,
        _inject: DeviceTensorId,
        _width: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "hc_combine",
            detail: "backend não implementa combine no plano".to_owned(),
        })
    }

    /// Como [`hc_combine`](Self::hc_combine), mas para `batch` tokens:
    /// `residual` tem `batch * streams * width` valores, `block` tem
    /// `batch * width` e `inject` tem `batch * streams` (um bloco por token,
    /// na ordem dos tokens). A implementação padrão retorna erro.
    fn hc_combine_batch(
        &mut self,
        _residual: DeviceTensorId,
        _block: DeviceTensorId,
        _inject: DeviceTensorId,
        _batch: usize,
        _width: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "hc_combine_batch",
            detail: "backend não implementa combine em lote no plano".to_owned(),
        })
    }

    /// Registra `output[i] = silu(input[i] * scalar)`.
    fn silu_scaled(
        &mut self,
        _input: DeviceTensorId,
        _scalar: f32,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "silu_scaled",
            detail: "backend não implementa silu com escala no plano".to_owned(),
        })
    }

    /// Registra conv causal depthwise com SiLU e histórico persistente.
    ///
    /// `input` e `output` têm `channels` valores; `weight` é
    /// `[channels, kernel]` em F32 no layout `c * kernel + j`; `history` tem
    /// `(kernel - 1) * channels` valores em ordem cronológica e é atualizado
    /// no lugar (desloca as linhas e grava `input` na última).
    fn delta_conv_silu(
        &mut self,
        _input: DeviceTensorId,
        _weight: &Tensor,
        _history: DeviceTensorId,
        _channels: usize,
        _kernel: usize,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "delta_conv_silu",
            detail: "backend não implementa conv com SiLU no plano".to_owned(),
        })
    }

    /// Registra L2 norm por cabeça no lugar: `x /= sqrt(sum(x^2) + epsilon)`.
    ///
    /// `input` tem `heads * head_dim` valores e é atualizado no lugar.
    fn l2_norm_heads(
        &mut self,
        _input: DeviceTensorId,
        _heads: usize,
        _head_dim: usize,
        _epsilon: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "l2_norm_heads",
            detail: "backend não implementa L2 norm por cabeça no plano".to_owned(),
        })
    }

    /// Registra a ativação dos parâmetros da delta net.
    ///
    /// `raw` tem `2 * n` valores (`beta` cru e depois `alpha` cru); `dt` e
    /// `ssm_a` são vetores F32 de `n`; `beta` recebe `sigmoid(raw[h])` e
    /// `gate` recebe `softplus(raw[n + h] + dt[h]) * ssm_a[h]`.
    fn delta_gates(
        &mut self,
        _raw: DeviceTensorId,
        _dt: &Tensor,
        _ssm_a: &Tensor,
        _beta: DeviceTensorId,
        _gate: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "delta_gates",
            detail: "backend não implementa ativação de portões no plano".to_owned(),
        })
    }

    /// Registra um passo da recorrência delta net com estado persistente.
    ///
    /// `state` tem `n_v_heads * head_dim * head_dim` valores, transposto por
    /// cabeça (`M[j * head_dim + i] = S[i][j]`), e é atualizado no lugar;
    /// `q`/`k` têm `n_k_heads * head_dim`; `v`/`output` têm
    /// `n_v_heads * head_dim`; `gate`/`beta` têm `n_v_heads`.
    #[allow(clippy::too_many_arguments)]
    fn delta_recurrence(
        &mut self,
        _state: DeviceTensorId,
        _q: DeviceTensorId,
        _k: DeviceTensorId,
        _v: DeviceTensorId,
        _gate: DeviceTensorId,
        _beta: DeviceTensorId,
        _n_k_heads: usize,
        _head_dim: usize,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "delta_recurrence",
            detail: "backend não implementa a recorrência delta net no plano".to_owned(),
        })
    }

    /// Registra RMSNorm por cabeça com gama e gate sigmoide de `z`.
    ///
    /// `input`, `z` e `output` têm `n_heads * head_dim` valores; `weight` tem
    /// `head_dim` gamas F32. `output = input * scale * weight[i] * sigmoid(z)`,
    /// com `scale = 1 / sqrt(mean(input^2) + epsilon)` por cabeça.
    fn gated_norm_heads(
        &mut self,
        _input: DeviceTensorId,
        _z: DeviceTensorId,
        _weight: &Tensor,
        _head_dim: usize,
        _epsilon: f32,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "gated_norm_heads",
            detail: "backend não implementa norma com gate por cabeça no plano".to_owned(),
        })
    }

    /// Obtém os tensores residentes do estado recorrente de uma camada linear.
    ///
    /// O backend pode manter buffers persistentes por `cache_id`/`layer` entre
    /// planos, como no cache K/V. Na primeira utilização (ou quando `upload` é
    /// verdadeiro) o conteúdo de `history`/`state` é enviado ao dispositivo;
    /// nas demais, o buffer existente é reutilizado sem ler o host. Retorna os
    /// identificadores de histórico e estado para uso nas demais operações do
    /// plano. A implementação padrão retorna erro.
    fn attach_delta_state(
        &mut self,
        _cache_id: u64,
        _layer: usize,
        _history: &[f32],
        _state: &[f32],
        _upload: bool,
    ) -> Result<(DeviceTensorId, DeviceTensorId), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "attach_delta_state",
            detail: "backend não mantém estado recorrente no plano".to_owned(),
        })
    }

    /// Registra RMSNorm por cabeça com gama compartilhada entre cabeças.
    ///
    /// `input` e `output` têm `heads * head_dim` valores F32; `weight` tem
    /// `head_dim` gamas F32. A soma dos quadrados é linear na ordem das
    /// dimensões, com divisão e recíproco de raiz determinísticos (o mesmo de
    /// `qwen4::math::rms_norm_heads_in_place`). A implementação padrão
    /// retorna erro.
    fn rms_norm_heads(
        &mut self,
        _input: DeviceTensorId,
        _weight: &Tensor,
        _head_dim: usize,
        _epsilon: f32,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "rms_norm_heads",
            detail: "backend não implementa RMSNorm por cabeça no plano".to_owned(),
        })
    }

    /// Registra RoPE tabular sobre as primeiras `rope_dim` dimensões.
    ///
    /// `input` é `[n_heads, head_dim]` ou `[lote, n_heads, head_dim]`; `table`
    /// é um tensor F32 do plano com forma `[lote, rope_dim]`, com
    /// `cos[0..half]` seguido de `sin[0..half]` por linha
    /// (`half = rope_dim / 2`). Os pares girados são `(i, i + half)` dentro
    /// das primeiras `rope_dim` dimensões; as demais não mudam. A
    /// implementação padrão retorna erro.
    fn rope_table_partial(
        &mut self,
        _input: DeviceTensorId,
        _table: DeviceTensorId,
        _rope_dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "rope_table_partial",
            detail: "backend não implementa RoPE tabular parcial no plano".to_owned(),
        })
    }

    /// Grava K e V F32 (`[n_kv, head_dim]`) no cache q4_0 na posição dada.
    ///
    /// `keys` e `values` são tensores residentes q4_0 de forma
    /// `[n_kv, capacity, head_dim]`; `k` e `v` têm `n_kv * head_dim` valores
    /// F32. A quantização é a mesma de `q4_0::quantize_block`. A
    /// implementação padrão retorna erro.
    #[allow(clippy::too_many_arguments)]
    fn kv_write_q4_0(
        &mut self,
        _keys: DeviceTensorId,
        _values: DeviceTensorId,
        _k: DeviceTensorId,
        _v: DeviceTensorId,
        _n_kv: usize,
        _head_dim: usize,
        _capacity: usize,
        _position: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "kv_write_q4_0",
            detail: "backend não escreve KV q4_0 no plano".to_owned(),
        })
    }

    /// Registra `output[i] = input[i] * sigmoid(gate[i])` elemento a elemento.
    ///
    /// `input`, `gate` e `output` têm a mesma quantidade de valores F32;
    /// `output` pode ser o próprio `input`. A implementação padrão retorna
    /// erro.
    fn sigmoid_mul(
        &mut self,
        _input: DeviceTensorId,
        _gate: DeviceTensorId,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "sigmoid_mul",
            detail: "backend não implementa gate sigmoide no plano".to_owned(),
        })
    }

    /// Pontua `blocks` blocos do indexador QSA.
    ///
    /// `query` tem `n_heads * dim` valores F32; `pooled` tem as chaves
    /// agrupadas por bloco em linhas de `dim`; `scores` recebe `blocks`
    /// valores F32 com `sum_h max(dot(query[h], pooled[b]), 0) * scale`. A
    /// implementação padrão retorna erro.
    #[allow(clippy::too_many_arguments)]
    fn indexer_score(
        &mut self,
        _query: DeviceTensorId,
        _pooled: DeviceTensorId,
        _n_heads: usize,
        _dim: usize,
        _blocks: usize,
        _scale: f32,
        _scores: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "indexer_score",
            detail: "backend não pontua blocos do indexador no plano".to_owned(),
        })
    }

    /// Fecha um bloco do indexador: média das `kpool` chaves cruas do bloco,
    /// RMSNorm com `weight` e RoPE tabular (`table`) na linha `block` de
    /// `pooled`.
    ///
    /// `raw` tem as chaves cruas `[capacity, dim]`; `weight` tem `dim` gamas
    /// F32; `table` tem `rope_dim` valores (`cos[0..half]`, `sin[0..half]`);
    /// `pooled` tem as chaves agrupadas `[max_blocks, dim]`. A implementação
    /// padrão retorna erro.
    #[allow(clippy::too_many_arguments)]
    fn indexer_pool(
        &mut self,
        _raw: DeviceTensorId,
        _weight: &Tensor,
        _table: DeviceTensorId,
        _pooled: DeviceTensorId,
        _dim: usize,
        _kpool: usize,
        _first: usize,
        _block: usize,
        _rope_dim: usize,
        _epsilon: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "indexer_pool",
            detail: "backend não agrupa chaves do indexador no plano".to_owned(),
        })
    }

    /// Atenção GQA sobre células selecionadas lendo K/V q4_0 residentes.
    ///
    /// `query` e `output` têm `n_heads * head_dim` valores F32; `keys` e
    /// `values` são tensores q4_0 `[n_kv, capacity, head_dim]`; `cells` tem
    /// `n_cells` índices u32 (armazenados em um tensor F32 do plano). A
    /// implementação padrão retorna erro.
    #[allow(clippy::too_many_arguments)]
    fn attention_selected_q4_0(
        &mut self,
        _query: DeviceTensorId,
        _keys: DeviceTensorId,
        _values: DeviceTensorId,
        _cells: DeviceTensorId,
        _n_heads: usize,
        _n_kv: usize,
        _head_dim: usize,
        _capacity: usize,
        _scale: f32,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "attention_selected_q4_0",
            detail: "backend não atende células selecionadas no plano".to_owned(),
        })
    }

    /// Atenção GQA sobre o prefixo `0..n_cells` lendo K/V q4_0 residentes.
    ///
    /// Mesma atenção de [`Self::attention_selected_q4_0`], mas sem lista de
    /// índices: atende exatamente as `n_cells` primeiras posições, caso em que
    /// a seleção de células do indexador é a identidade (todos os blocos
    /// completos cabem no `top_k`). A implementação padrão retorna erro.
    #[allow(clippy::too_many_arguments)]
    fn attention_prefix_q4_0(
        &mut self,
        _query: DeviceTensorId,
        _keys: DeviceTensorId,
        _values: DeviceTensorId,
        _n_cells: usize,
        _n_heads: usize,
        _n_kv: usize,
        _head_dim: usize,
        _capacity: usize,
        _scale: f32,
        _output: DeviceTensorId,
    ) -> Result<(), BackendError> {
        Err(BackendError::ExecutionFailed {
            op: "attention_prefix_q4_0",
            detail: "backend não atende o prefixo de células no plano".to_owned(),
        })
    }

    /// Anexa o estado QSA persistente de uma camada: K/V q4_0 e as chaves
    /// cruas/agrupadas do indexador em F32.
    ///
    /// `keys` e `values` têm forma `[n_kv, capacity, head_dim]` em q4_0;
    /// `raw` tem `capacity * index_dim` valores e `pooled` tem
    /// `max_blocks * index_dim` valores F32 (linhas de `index_dim`,
    /// `max_blocks = ceil(capacity / kpool)`). Quando `upload` é verdadeiro,
    /// as `valid_positions` primeiras posições de K/V/cruas e os
    /// `valid_positions / kpool` primeiros blocos agrupados são enviados ao
    /// dispositivo; quando falso, os buffers existentes são reutilizados sem
    /// ler o host (erro se ausentes). Retorna os IDs de chaves, valores,
    /// chaves cruas e chaves agrupadas. A implementação padrão retorna erro.
    #[allow(clippy::too_many_arguments)]
    fn attach_qsa_state(
        &mut self,
        _cache_id: u64,
        _layer: usize,
        _keys: &Tensor,
        _values: &Tensor,
        _raw: &[f32],
        _pooled: &[f32],
        _index_dim: usize,
        _kpool: usize,
        _valid_positions: usize,
        _upload: bool,
    ) -> Result<
        (
            DeviceTensorId,
            DeviceTensorId,
            DeviceTensorId,
            DeviceTensorId,
        ),
        BackendError,
    > {
        Err(BackendError::ExecutionFailed {
            op: "attach_qsa_state",
            detail: "backend não mantém estado QSA no plano".to_owned(),
        })
    }
}
