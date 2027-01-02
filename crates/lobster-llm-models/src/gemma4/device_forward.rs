//! Forward do Gemma 4 denso pelo plano residente no dispositivo.
//!
//! O plano cobre embedding, PLE, as camadas (normas, projeções, QK-norm por
//! cabeça, RoPE por tabela, atenção com janela, KV compartilhado, GELU-mul e
//! escala por camada) e a saída. Só os K/V novos das camadas com KV próprio e
//! os logits voltam ao host; sem plano (CPU/WGPU) o chamador usa a referência.

use lobster_core_backend::{Backend, DevicePlan, DeviceTensorId};
use lobster_core_tensor::{DType, Shape, Tensor};

use crate::ModelError;

use super::model::{Gemma4Model, Layer};
use super::{Gemma4Cache, argmax, math};

/// Indica se o plano residente está ligado (`LOBSTER_GEMMA4_PLAN=0` desliga).
///
/// Serve para A/B entre o plano e o caminho de referência host no Vulkan.
pub(super) fn plan_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LOBSTER_GEMMA4_PLAN")
            .map(|value| value != "0")
            .unwrap_or(true)
    })
}

/// Aloca um tensor F32 residente com as dimensões informadas.
fn alloc(plan: &mut dyn DevicePlan, dims: &[usize]) -> Result<DeviceTensorId, ModelError> {
    Ok(plan.alloc(Shape::new(dims.to_vec()), DType::F32)?)
}

// Sobe a tabela de RoPE `[lote, head_dim]` (cos seguido de sin por linha) das
// posições `start_position..start_position+lote`; sem frequências, retorna None.
pub(super) fn upload_rope_table(
    plan: &mut dyn DevicePlan,
    frequencies: &[f32],
    start_position: usize,
    batch: usize,
) -> Result<Option<DeviceTensorId>, ModelError> {
    if frequencies.is_empty() {
        return Ok(None);
    }
    let half = frequencies.len();
    let dim = half * 2;
    let mut values = vec![0.0f32; batch * dim];
    let mut sin = Vec::new();
    let mut cos = Vec::new();
    for token in 0..batch {
        math::rope_sin_cos_into(start_position + token, frequencies, &mut sin, &mut cos);
        let row = &mut values[token * dim..(token + 1) * dim];
        row[..half].copy_from_slice(&cos);
        row[half..].copy_from_slice(&sin);
    }
    let host = Tensor::from_f32(Shape::new(vec![batch, dim]), values)?;
    let id = alloc(plan, &[batch, dim])?;
    plan.upload(id, &host)?;
    Ok(Some(id))
}

// Consulta a linha PLE de cada token na tabela Q5_K (host), no layout
// `[token, camada, per_layer]` das projeções do plano.
fn ple_table(
    model: &Gemma4Model,
    backend: &dyn Backend,
    tokens: &[u32],
) -> Result<Tensor, ModelError> {
    let c = &model.config;
    let n_layers = c.layers.len();
    let width = n_layers * c.per_layer;
    let mut values = Vec::with_capacity(tokens.len() * width);
    for &token in tokens {
        let row = model.per_token.row(backend, token as usize)?;
        if row.len() != width {
            return Err(ModelError::InvalidConfig("linha PLE com largura inválida"));
        }
        values.extend_from_slice(&row);
    }
    Ok(Tensor::from_f32(
        Shape::new(vec![tokens.len() * n_layers, c.per_layer]),
        values,
    )?)
}

/// Estado de execução de um bloco de `m` tokens ativos no plano.
struct Runner<'a> {
    plan: &'a mut dyn DevicePlan,
    model: &'a Gemma4Model,
    m: usize,
    start_position: usize,
    /// Índice do primeiro token ativo dentro da tabela PLE mista.
    ple_token: usize,
    kv: &'a [Option<(DeviceTensorId, DeviceTensorId)>],
    rope_local: Option<DeviceTensorId>,
    rope_global: Option<DeviceTensorId>,
    ple: DeviceTensorId,
    x: DeviceTensorId,
    tmp: DeviceTensorId,
    norm: DeviceTensorId,
    projected: DeviceTensorId,
    readbacks: Vec<(usize, DeviceTensorId, DeviceTensorId, usize)>,
}

impl Runner<'_> {
    // Resolve os buffers K/V residentes da camada de origem do KV.
    fn kv_pair(&self, source: usize) -> Result<(DeviceTensorId, DeviceTensorId), ModelError> {
        self.kv
            .get(source)
            .copied()
            .flatten()
            .ok_or(ModelError::InvalidConfig("camada KV sem cache"))
    }

    // Executa as camadas `from..to` em ordem.
    fn run_layers(&mut self, from: usize, to: usize) -> Result<(), ModelError> {
        for layer in from..to {
            self.run_layer(layer)?;
        }
        Ok(())
    }

    // Executa uma camada completa: atenção com KV compartilhado, FFN e PLE.
    fn run_layer(&mut self, i: usize) -> Result<(), ModelError> {
        let model = self.model;
        let c = &model.config;
        let s = &c.summary;
        let spec = &c.layers[i];
        let layer: &Layer = &model.layers[i];
        let norms = &model.norms.layers[i];
        let eps = s.rms_epsilon;
        let m = self.m;
        let dim = spec.head_dim;
        let n_heads = s.n_heads;
        let n_kv = s.n_kv_heads;
        let q_dim = n_heads * dim;
        let kv_dim = n_kv * dim;
        let ffn = spec.ffn;
        let own_kv = spec.kv_source == i;
        let table = if spec.local {
            self.rope_local
                .ok_or(ModelError::InvalidConfig("tabela RoPE local ausente"))?
        } else {
            self.rope_global
                .ok_or(ModelError::InvalidConfig("tabela RoPE global ausente"))?
        };

        self.plan
            .rms_norm_batch(self.x, &norms.attn, eps, self.norm)?;
        let q = alloc(&mut *self.plan, &[m, q_dim])?;
        let attn = alloc(&mut *self.plan, &[m, q_dim])?;
        if own_kv {
            let k_weight = layer
                .k
                .as_ref()
                .ok_or(ModelError::InvalidConfig("K ausente"))?;
            let k = alloc(&mut *self.plan, &[m, kv_dim])?;
            let v = alloc(&mut *self.plan, &[m, kv_dim])?;
            if let Some(v_weight) = &layer.v {
                self.plan.mat_mul_group(
                    self.norm,
                    &mut [(&layer.q, q), (k_weight, k), (v_weight, v)],
                )?;
            } else {
                self.plan
                    .mat_mul_group(self.norm, &mut [(&layer.q, q), (k_weight, k)])?;
                self.plan.copy_region(k, 0, v, 0, m * kv_dim * 4)?;
            }
            let k_norm = norms
                .k
                .as_ref()
                .ok_or(ModelError::InvalidConfig("K norm ausente"))?;
            // QK-norm por cabeça (e RMS sem peso em V), depois RoPE por tabela.
            self.plan.reshape(q, Shape::new(vec![m * n_heads, dim]))?;
            self.plan.rms_norm_batch(q, &norms.q, eps, q)?;
            self.plan.reshape(q, Shape::new(vec![m, n_heads, dim]))?;
            self.plan.reshape(k, Shape::new(vec![m * n_kv, dim]))?;
            self.plan.rms_norm_batch(k, k_norm, eps, k)?;
            self.plan.reshape(k, Shape::new(vec![m, n_kv, dim]))?;
            self.plan.reshape(v, Shape::new(vec![m * n_kv, dim]))?;
            self.plan.rms_norm_batch(v, &norms.v_ones, eps, v)?;
            self.plan.reshape(v, Shape::new(vec![m, n_kv, dim]))?;
            self.plan.rope_table(q, table)?;
            self.plan.rope_table(k, table)?;
            if m == 1 {
                // Com um token o append_kv espera K/V em rank 2 [n_kv, head_dim].
                self.plan.reshape(k, Shape::new(vec![n_kv, dim]))?;
                self.plan.reshape(v, Shape::new(vec![n_kv, dim]))?;
            }
            let (keys, values) = self.kv_pair(spec.kv_source)?;
            self.plan
                .append_kv(keys, values, k, v, self.start_position, m)?;
            self.plan.request_readback(k)?;
            self.plan.request_readback(v)?;
            self.readbacks.push((i, k, v, m));
        } else {
            self.plan.mat_mul(&layer.q, self.norm, q)?;
            self.plan.reshape(q, Shape::new(vec![m * n_heads, dim]))?;
            self.plan.rms_norm_batch(q, &norms.q, eps, q)?;
            self.plan.reshape(q, Shape::new(vec![m, n_heads, dim]))?;
            self.plan.rope_table(q, table)?;
        }

        let (keys, values) = self.kv_pair(spec.kv_source)?;
        self.plan.reshape(attn, Shape::new(vec![m, n_heads, dim]))?;
        self.plan.attention_batch_windowed(
            q,
            keys,
            values,
            self.start_position,
            spec.local.then_some(c.window),
            1.0,
            attn,
        )?;
        self.plan.reshape(attn, Shape::new(vec![m, q_dim]))?;
        self.plan
            .mat_mul(&layer.attention_out, attn, self.projected)?;
        self.plan
            .rms_norm_batch(self.projected, &norms.attn_post, eps, self.norm)?;
        self.plan.add(self.x, self.norm, self.tmp)?;
        std::mem::swap(&mut self.x, &mut self.tmp);

        self.plan
            .rms_norm_batch(self.x, &norms.ffn, eps, self.norm)?;
        let gate = alloc(&mut *self.plan, &[m, ffn])?;
        let up = alloc(&mut *self.plan, &[m, ffn])?;
        let activated = alloc(&mut *self.plan, &[m, ffn])?;
        self.plan
            .mat_mul_group(self.norm, &mut [(&layer.gate, gate), (&layer.up, up)])?;
        self.plan.gelu_mul(gate, up, activated)?;
        self.plan.mat_mul(&layer.down, activated, self.projected)?;
        self.plan
            .rms_norm_batch(self.projected, &norms.ffn_post, eps, self.norm)?;
        self.plan.add(self.x, self.norm, self.tmp)?;
        std::mem::swap(&mut self.x, &mut self.tmp);

        let per_layer = c.per_layer;
        let n_layers = c.layers.len();
        let gate_ple = alloc(&mut *self.plan, &[m, per_layer])?;
        let ple_slice = alloc(&mut *self.plan, &[m, per_layer])?;
        let gated = alloc(&mut *self.plan, &[m, per_layer])?;
        self.plan.mat_mul(&layer.input_gate, self.x, gate_ple)?;
        // Fatia da camada `i` para os tokens ativos (passo entre tokens).
        let row = self.ple_token * n_layers + i;
        self.plan.copy_rows(
            self.ple,
            row * per_layer * 4,
            n_layers * per_layer * 4,
            ple_slice,
            0,
            per_layer * 4,
            m,
        )?;
        self.plan.gelu_mul(gate_ple, ple_slice, gated)?;
        self.plan
            .mat_mul(&layer.projection, gated, self.projected)?;
        self.plan
            .rms_norm_batch(self.projected, &norms.post, eps, self.norm)?;
        self.plan
            .add_scaled(self.x, self.norm, layer.scale, self.tmp)?;
        std::mem::swap(&mut self.x, &mut self.tmp);
        Ok(())
    }
}

/// Saídas pedidas a uma execução do plano.
enum PlanOutput<'a> {
    /// Sem logits nem hidden (blocos intermediários de prefill).
    None,
    /// Logits e, opcionalmente, hidden pós-norma apenas do último token.
    LastToken {
        logits: &'a mut Tensor,
        hidden: Option<&'a mut Vec<f32>>,
    },
    /// Logits e hidden pós-norma de todas as linhas do lote, em row-major.
    AllRows {
        logits: &'a mut Vec<f32>,
        hidden: &'a mut Vec<f32>,
    },
    /// Token argmax e hidden pós-norma de todas as linhas do lote.
    AllRowsArgmax {
        tokens: &'a mut Vec<u32>,
        hidden: &'a mut Vec<f32>,
    },
}

/// Executa `tokens` (um token ou um lote de prefill) pelo plano residente.
///
/// Retorna `Ok(false)` quando o backend não oferece plano; nesse caso nada
/// foi alocado nem gravado no cache e o chamador deve usar a referência.
pub(super) fn forward_plan(
    model: &Gemma4Model,
    backend: &dyn Backend,
    tokens: &[u32],
    cache: &mut Gemma4Cache,
    logits: Option<&mut Tensor>,
) -> Result<bool, ModelError> {
    let output = match logits {
        Some(logits) => PlanOutput::LastToken {
            logits,
            hidden: None,
        },
        None => PlanOutput::None,
    };
    forward_plan_with(model, backend, tokens, cache, output)
}

/// Executa o último token do prompt pelo plano e devolve logits e hidden
/// pós-norma final (entrada do assistant MTP).
///
/// Retorna `Ok(false)` sem tocar no cache quando o backend não oferece plano.
pub(super) fn forward_plan_last_hidden(
    model: &Gemma4Model,
    backend: &dyn Backend,
    token: u32,
    cache: &mut Gemma4Cache,
    logits: &mut Tensor,
    hidden: &mut Vec<f32>,
) -> Result<bool, ModelError> {
    forward_plan_with(
        model,
        backend,
        &[token],
        cache,
        PlanOutput::LastToken {
            logits,
            hidden: Some(hidden),
        },
    )
}

/// Executa um lote pelo plano devolvendo logits e hidden pós-norma de todas as
/// linhas (verificação do MTP).
///
/// Retorna `Ok(false)` sem tocar no cache quando o backend não oferece plano.
pub(super) fn forward_plan_all_outputs(
    model: &Gemma4Model,
    backend: &dyn Backend,
    tokens: &[u32],
    cache: &mut Gemma4Cache,
    logits: &mut Vec<f32>,
    hidden: &mut Vec<f32>,
) -> Result<bool, ModelError> {
    forward_plan_with(
        model,
        backend,
        tokens,
        cache,
        PlanOutput::AllRows { logits, hidden },
    )
}

/// Executa um lote pelo plano devolvendo apenas o token argmax e o hidden
/// pós-norma de cada linha (verificação MTP no dispositivo).
///
/// Evita trazer o vocabulário inteiro ao host: o plano calcula o argmax por
/// linha com `argmax_rows` e lê apenas `[linhas, 2]`. Backends sem esse kernel
/// caem na leitura completa dos logits, com o mesmo resultado. Retorna
/// `Ok(false)` sem tocar no cache quando o backend não oferece plano.
pub(super) fn forward_plan_all_argmax(
    model: &Gemma4Model,
    backend: &dyn Backend,
    tokens: &[u32],
    cache: &mut Gemma4Cache,
    out_tokens: &mut Vec<u32>,
    hidden: &mut Vec<f32>,
) -> Result<bool, ModelError> {
    forward_plan_with(
        model,
        backend,
        tokens,
        cache,
        PlanOutput::AllRowsArgmax {
            tokens: out_tokens,
            hidden,
        },
    )
}

// Lê o hidden pós-norma de `out_m` linhas do plano e o anexa ao vetor.
fn read_hidden(
    plan: &mut dyn DevicePlan,
    tensor: DeviceTensorId,
    rows: usize,
    embd: usize,
    hidden: &mut Vec<f32>,
) -> Result<(), ModelError> {
    let mut buf = Tensor::zeros_f32(Shape::new(vec![rows, embd]))?;
    plan.read_output(tensor, &mut buf)?;
    hidden.extend_from_slice(
        buf.as_f32()
            .ok_or(ModelError::InvalidConfig("hidden deve ser F32"))?,
    );
    Ok(())
}

// Núcleo comum: monta o plano, registra as camadas e lê as saídas pedidas.
fn forward_plan_with(
    model: &Gemma4Model,
    backend: &dyn Backend,
    tokens: &[u32],
    cache: &mut Gemma4Cache,
    output: PlanOutput<'_>,
) -> Result<bool, ModelError> {
    if !plan_enabled() {
        return Ok(false);
    }
    let Some(mut plan) = backend.begin_device_plan()? else {
        return Ok(false);
    };
    let c = &model.config;
    let s = &c.summary;
    let batch = tokens.len();
    let start_position = cache.len();
    let embd = s.n_embd;
    let n_layers = c.layers.len();
    let per_layer = c.per_layer;
    let ple_width = per_layer * n_layers;
    let eps = s.rms_epsilon;
    let n_kv = s.n_kv_heads;
    let wants_output = !matches!(output, PlanOutput::None);

    // Buffers persistentes de K/V das camadas que produzem KV.
    let cache_id = cache.device_id();
    let mut kv: Vec<Option<(DeviceTensorId, DeviceTensorId)>> = vec![None; n_layers];
    for (i, spec) in c.layers.iter().enumerate() {
        if spec.kv_source == i {
            kv[i] = Some(plan.attach_kv_cache(
                cache_id,
                i,
                cache.keys_storage(i),
                cache.values_storage(i),
                start_position,
            )?);
        }
    }

    let x = alloc(&mut *plan, &[batch, embd])?;
    let tmp = alloc(&mut *plan, &[batch, embd])?;
    let norm = alloc(&mut *plan, &[batch, embd])?;
    let projected = alloc(&mut *plan, &[batch, embd])?;
    plan.embedding_batch(&model.embedding, tokens, x)?;
    plan.scale(x, (embd as f32).sqrt(), x)?;

    // PLE: projeção em lote, norma por bloco e mistura com a linha da tabela.
    let ple_proj = alloc(&mut *plan, &[batch, ple_width])?;
    plan.mat_mul(&model.per_projection, x, ple_proj)?;
    plan.scale(ple_proj, (embd as f32).sqrt().recip(), ple_proj)?;
    plan.reshape(ple_proj, Shape::new(vec![batch * n_layers, per_layer]))?;
    let ple_norm = alloc(&mut *plan, &[batch * n_layers, per_layer])?;
    plan.rms_norm_batch(ple_proj, &model.norms.per_norm, eps, ple_norm)?;
    let table_host = ple_table(model, backend, tokens)?;
    let ple_table = alloc(&mut *plan, &[batch * n_layers, per_layer])?;
    plan.upload(ple_table, &table_host)?;
    let inv_sqrt_two = std::f32::consts::FRAC_1_SQRT_2;
    let table_scale = (per_layer as f32).sqrt() * inv_sqrt_two;
    plan.scale(ple_norm, inv_sqrt_two, ple_norm)?;
    plan.scale(ple_table, table_scale, ple_table)?;
    plan.add(ple_norm, ple_table, ple_proj)?;

    let rope_local = upload_rope_table(&mut *plan, &model.rope_local, start_position, batch)?;
    let rope_global = upload_rope_table(&mut *plan, &model.rope_global, start_position, batch)?;

    // Camadas com KV compartilhado não escrevem no cache: em lote, elas só
    // importam para os logits do último token (e só se logits forem pedidos).
    // Com saídas por linha (verificação MTP), todas as linhas percorrem todas
    // as camadas.
    let split = if batch > 1 && matches!(output, PlanOutput::LastToken { .. }) {
        c.layers
            .iter()
            .enumerate()
            .position(|(i, spec)| spec.kv_source != i)
    } else {
        None
    };
    let mut out_m = batch;
    let (out_x, readbacks) = if let Some(first) = split {
        let mut runner = Runner {
            plan: &mut *plan,
            model,
            m: batch,
            start_position,
            ple_token: 0,
            kv: &kv,
            rope_local,
            rope_global,
            ple: ple_proj,
            x,
            tmp,
            norm,
            projected,
            readbacks: Vec::new(),
        };
        runner.run_layers(0, first)?;
        let mut out_x = runner.x;
        let mut readbacks = std::mem::take(&mut runner.readbacks);
        drop(runner);
        if wants_output {
            let tail_x = alloc(&mut *plan, &[1, embd])?;
            plan.copy_region(out_x, (batch - 1) * embd * 4, tail_x, 0, embd * 4)?;
            let tail_start = start_position + batch - 1;
            let tail_local = upload_rope_table(&mut *plan, &model.rope_local, tail_start, 1)?;
            let tail_global = upload_rope_table(&mut *plan, &model.rope_global, tail_start, 1)?;
            let tail_tmp = alloc(&mut *plan, &[1, embd])?;
            let tail_norm = alloc(&mut *plan, &[1, embd])?;
            let tail_projected = alloc(&mut *plan, &[1, embd])?;
            let mut tail = Runner {
                plan: &mut *plan,
                model,
                m: 1,
                start_position: tail_start,
                ple_token: batch - 1,
                kv: &kv,
                rope_local: tail_local,
                rope_global: tail_global,
                ple: ple_proj,
                x: tail_x,
                tmp: tail_tmp,
                norm: tail_norm,
                projected: tail_projected,
                readbacks: Vec::new(),
            };
            tail.run_layers(first, n_layers)?;
            out_x = tail.x;
            out_m = 1;
            readbacks.extend(std::mem::take(&mut tail.readbacks));
            drop(tail);
        }
        (out_x, readbacks)
    } else {
        let mut runner = Runner {
            plan: &mut *plan,
            model,
            m: batch,
            start_position,
            ple_token: 0,
            kv: &kv,
            rope_local,
            rope_global,
            ple: ple_proj,
            x,
            tmp,
            norm,
            projected,
            readbacks: Vec::new(),
        };
        runner.run_layers(0, n_layers)?;
        let out_x = runner.x;
        let readbacks = std::mem::take(&mut runner.readbacks);
        drop(runner);
        (out_x, readbacks)
    };

    // Saídas: norma final (+ projeção da cabeça) conforme o modo pedido.
    let weight = model.output.as_ref().unwrap_or(&model.embedding);
    let mut last_id = None;
    let mut last_norm = None;
    let mut all_norm = None;
    let mut all_logits = None;
    let mut all_argmax = None;
    match &output {
        PlanOutput::None => {}
        PlanOutput::LastToken { hidden, .. } => {
            let last = alloc(&mut *plan, &[1, embd])?;
            let offset = out_m.saturating_sub(1) * embd * 4;
            plan.copy_region(out_x, offset, last, 0, embd * 4)?;
            let norm_last = alloc(&mut *plan, &[1, embd])?;
            plan.rms_norm_batch(last, &model.norms.output, eps, norm_last)?;
            let id = alloc(&mut *plan, &[1, s.n_vocab])?;
            plan.mat_mul(weight, norm_last, id)?;
            plan.request_readback(id)?;
            last_id = Some(id);
            if hidden.is_some() {
                // O hidden pós-norma final é a própria entrada da cabeça.
                plan.request_readback(norm_last)?;
                last_norm = Some(norm_last);
            }
        }
        PlanOutput::AllRows { .. } => {
            let norm_all = alloc(&mut *plan, &[out_m, embd])?;
            plan.rms_norm_batch(out_x, &model.norms.output, eps, norm_all)?;
            plan.request_readback(norm_all)?;
            let ids = alloc(&mut *plan, &[out_m, s.n_vocab])?;
            plan.mat_mul(weight, norm_all, ids)?;
            plan.request_readback(ids)?;
            all_norm = Some(norm_all);
            all_logits = Some(ids);
        }
        PlanOutput::AllRowsArgmax { .. } => {
            let norm_all = alloc(&mut *plan, &[out_m, embd])?;
            plan.rms_norm_batch(out_x, &model.norms.output, eps, norm_all)?;
            plan.request_readback(norm_all)?;
            let ids = alloc(&mut *plan, &[out_m, s.n_vocab])?;
            plan.mat_mul(weight, norm_all, ids)?;
            let argmax_id = alloc(&mut *plan, &[out_m, 2])?;
            // Sem `argmax_rows` (backend sem o kernel), lê os logits inteiros.
            if plan.argmax_rows(ids, argmax_id).is_ok() {
                plan.request_readback(argmax_id)?;
                all_argmax = Some(argmax_id);
            } else {
                plan.request_readback(ids)?;
            }
            all_norm = Some(norm_all);
            all_logits = Some(ids);
        }
    }
    for &(_, k, v, _) in &readbacks {
        plan.request_readback(k)?;
        plan.request_readback(v)?;
    }
    plan.commit()?;

    // Espelha os K/V novos no cache do host, como o caminho de referência.
    for &(layer, k, v, rows) in &readbacks {
        let dim = c.layers[layer].head_dim;
        let mut k_buf = Tensor::zeros_f32(Shape::new(vec![rows, n_kv, dim]))?;
        let mut v_buf = Tensor::zeros_f32(Shape::new(vec![rows, n_kv, dim]))?;
        plan.read_output(k, &mut k_buf)?;
        plan.read_output(v, &mut v_buf)?;
        let kv_dim = n_kv * dim;
        let k_values = k_buf
            .as_f32()
            .ok_or(ModelError::InvalidConfig("K deve ser F32"))?;
        let v_values = v_buf
            .as_f32()
            .ok_or(ModelError::InvalidConfig("V deve ser F32"))?;
        for t in 0..rows {
            let range = t * kv_dim..(t + 1) * kv_dim;
            cache.write(
                layer,
                start_position + t,
                &k_values[range.clone()],
                &v_values[range],
                n_kv,
                dim,
            )?;
        }
    }
    match output {
        PlanOutput::None => {}
        PlanOutput::LastToken { logits, hidden } => {
            if let Some(hidden) = hidden {
                let id = last_norm.ok_or(ModelError::InvalidConfig(
                    "hidden do último token sem tensor de saída",
                ))?;
                let mut buf = Tensor::zeros_f32(Shape::new(vec![1, embd]))?;
                plan.read_output(id, &mut buf)?;
                let values = buf
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("hidden deve ser F32"))?;
                hidden.clear();
                hidden.extend_from_slice(values);
            }
            if let Some(id) = last_id {
                let mut buf = Tensor::zeros_f32(Shape::new(vec![s.n_vocab]))?;
                plan.read_output(id, &mut buf)?;
                let target = logits
                    .as_f32_mut()
                    .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
                let values = buf
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
                target.copy_from_slice(values);
                if c.softcap > 0.0 {
                    math::softcap(target, c.softcap);
                }
            }
        }
        PlanOutput::AllRows { logits, hidden } => {
            let norm_id = all_norm.ok_or(ModelError::InvalidConfig(
                "hidden do lote sem tensor de saída",
            ))?;
            read_hidden(&mut *plan, norm_id, out_m, embd, hidden)?;
            let logits_id = all_logits.ok_or(ModelError::InvalidConfig(
                "logits do lote sem tensor de saída",
            ))?;
            let mut lbuf = Tensor::zeros_f32(Shape::new(vec![out_m, s.n_vocab]))?;
            plan.read_output(logits_id, &mut lbuf)?;
            let values = lbuf
                .as_f32()
                .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
            if c.softcap > 0.0 {
                for row in values.chunks_exact(s.n_vocab) {
                    let start = logits.len();
                    logits.extend_from_slice(row);
                    math::softcap(&mut logits[start..], c.softcap);
                }
            } else {
                logits.extend_from_slice(values);
            }
        }
        PlanOutput::AllRowsArgmax { tokens, hidden } => {
            let norm_id = all_norm.ok_or(ModelError::InvalidConfig(
                "hidden do lote sem tensor de saída",
            ))?;
            read_hidden(&mut *plan, norm_id, out_m, embd, hidden)?;
            if let Some(argmax_id) = all_argmax {
                let mut buf = Tensor::zeros_f32(Shape::new(vec![out_m, 2]))?;
                plan.read_output(argmax_id, &mut buf)?;
                let values = buf
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("argmax deve ser F32"))?;
                for row in values.chunks_exact(2) {
                    tokens.push(argmax::decode_argmax(row, s.n_vocab)?);
                }
            } else {
                let logits_id = all_logits.ok_or(ModelError::InvalidConfig(
                    "logits do lote sem tensor de saída",
                ))?;
                let mut lbuf = Tensor::zeros_f32(Shape::new(vec![out_m, s.n_vocab]))?;
                plan.read_output(logits_id, &mut lbuf)?;
                let values = lbuf
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("logits devem ser F32"))?;
                for row in values.chunks_exact(s.n_vocab) {
                    let mut row_values = row.to_vec();
                    if c.softcap > 0.0 {
                        math::softcap(&mut row_values, c.softcap);
                    }
                    tokens.push(argmax::argmax_f32(&row_values)?);
                }
            }
        }
    }
    cache.commit_batch(batch);
    Ok(true)
}
