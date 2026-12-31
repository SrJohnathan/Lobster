//! Camada MoE: roteador, especialistas roteados e especialista compartilhado.

use lobster_core_backend::Backend;
use lobster_core_tensor::{DType, Tensor};

use crate::error::ModelError;
use crate::qwen4::profile::{Section, Timer};

use super::experts::{ExpertStack, SharedExpert};
use super::routing::{finalize_weights, select_top_k, sigmoid, softmax_into};
use super::scratch::MoeScratch;

/// Camada MoE de um bloco: roteador, especialistas roteados e compartilhado.
pub struct MoeLayer {
    pub(super) n_embd: usize,
    pub(super) n_expert: usize,
    pub(super) n_expert_used: usize,
    pub(super) n_ff: usize,
    pub(super) shared_ff: Option<usize>,
    pub(super) weight_scale: f32,
    pub(super) router: Tensor,
    pub(super) gate_exps: ExpertStack,
    pub(super) up_exps: ExpertStack,
    pub(super) down_exps: ExpertStack,
    pub(super) shared: Option<SharedExpert>,
}

impl MoeLayer {
    /// Monta e valida uma camada MoE a partir dos pesos já carregados.
    ///
    /// `router` é denso `[n_expert, n_embd]`; `gate_exps`/`up_exps` têm
    /// especialistas `[n_ff, n_embd]` e `down_exps` tem `[n_embd, n_ff]`.
    /// `weight_scale` só é aplicado quando diferente de 0 e 1 (0 é o padrão
    /// do llama.cpp para arquivos sem `expert_weights_scale`).
    /// Erros: formas ou contagens incompatíveis, `n_expert_used` fora de
    /// `1..=n_expert` ou escala não finita.
    pub fn new(
        router: Tensor,
        gate_exps: ExpertStack,
        up_exps: ExpertStack,
        down_exps: ExpertStack,
        n_expert_used: usize,
        weight_scale: f32,
        shared: Option<SharedExpert>,
    ) -> Result<Self, ModelError> {
        let router_dims = router.shape().dims();
        if router_dims.len() != 2 || router_dims[0] == 0 || router_dims[1] == 0 {
            return Err(ModelError::InvalidConfig("roteador MoE deve ser 2D"));
        }
        if !matches!(router.dtype(), DType::F32 | DType::F16) {
            return Err(ModelError::InvalidConfig("roteador MoE deve ser denso"));
        }
        let (n_expert, n_embd) = (router_dims[0], router_dims[1]);
        if gate_exps.len() != n_expert || up_exps.len() != n_expert || down_exps.len() != n_expert {
            return Err(ModelError::InvalidConfig(
                "quantidade de especialistas difere do roteador",
            ));
        }
        if gate_exps.shape() != up_exps.shape() {
            return Err(ModelError::InvalidConfig(
                "formas de gate e up dos especialistas diferem",
            ));
        }
        let [n_ff, cols] = gate_exps.shape();
        if n_ff == 0 || cols != n_embd || down_exps.shape() != [n_embd, n_ff] {
            return Err(ModelError::InvalidConfig(
                "formas dos especialistas incompatíveis com o roteador",
            ));
        }
        if n_expert_used == 0 || n_expert_used > n_expert {
            return Err(ModelError::InvalidConfig(
                "n_expert_used deve estar entre 1 e n_expert",
            ));
        }
        if !weight_scale.is_finite() {
            return Err(ModelError::InvalidConfig(
                "escala de pesos MoE não é finita",
            ));
        }
        let shared_ff = match &shared {
            Some(shared_expert) => {
                if shared_expert.gate_inp.len() != n_embd
                    || shared_expert.gate_inp.iter().any(|v| !v.is_finite())
                {
                    return Err(ModelError::InvalidConfig(
                        "gate do especialista compartilhado inválido",
                    ));
                }
                let gate_dims = shared_expert.gate.shape().dims();
                if gate_dims.len() != 2 || gate_dims[1] != n_embd || gate_dims[0] == 0 {
                    return Err(ModelError::InvalidConfig(
                        "formas do especialista compartilhado inválidas",
                    ));
                }
                let ff = gate_dims[0];
                if shared_expert.up.shape().dims() != [ff, n_embd]
                    || shared_expert.down.shape().dims() != [n_embd, ff]
                {
                    return Err(ModelError::InvalidConfig(
                        "formas do especialista compartilhado inválidas",
                    ));
                }
                Some(ff)
            }
            None => None,
        };
        Ok(Self {
            n_embd,
            n_expert,
            n_expert_used,
            n_ff,
            shared_ff,
            weight_scale,
            router,
            gate_exps,
            up_exps,
            down_exps,
            shared,
        })
    }

    /// Dimensão do embedding (`n_embd`).
    #[must_use]
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// Largura da FFN de cada especialista roteado.
    #[must_use]
    pub fn n_ff(&self) -> usize {
        self.n_ff
    }

    /// Quantidade de especialistas roteados.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// Quantidade de especialistas usados por token.
    #[must_use]
    pub fn n_expert_used(&self) -> usize {
        self.n_expert_used
    }

    /// Largura da FFN compartilhada, quando existe.
    #[must_use]
    pub fn shared_ff(&self) -> Option<usize> {
        self.shared_ff
    }

    /// Peso do roteador `[n_expert, n_embd]`.
    #[must_use]
    pub fn router(&self) -> &Tensor {
        &self.router
    }

    /// Pilha de gate dos especialistas roteados.
    #[must_use]
    pub fn gate_experts(&self) -> &ExpertStack {
        &self.gate_exps
    }

    /// Pilha de up dos especialistas roteados.
    #[must_use]
    pub fn up_experts(&self) -> &ExpertStack {
        &self.up_exps
    }

    /// Pilha de down dos especialistas roteados.
    #[must_use]
    pub fn down_experts(&self) -> &ExpertStack {
        &self.down_exps
    }

    /// Especialista compartilhado, quando presente.
    #[must_use]
    pub fn shared(&self) -> Option<&SharedExpert> {
        self.shared.as_ref()
    }

    /// Acrescenta as matrizes do especialista compartilhado à lista de pesos
    /// lineares pré-carregados na carga.
    ///
    /// As pilhas de especialistas roteados ficam de fora de propósito: cada
    /// token lê apenas `n_expert_used` dos `n_expert` especialistas e, no
    /// decode, o kernel bruto já é limitado por banda; repackar as pilhas
    /// custaria uma cópia da ordem do modelo inteiro em RAM.
    pub(crate) fn push_linear_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        if let Some(shared) = &self.shared {
            out.push(&shared.gate);
            out.push(&shared.up);
            out.push(&shared.down);
        }
    }

    /// Escala do especialista compartilhado: `sigmoid(dot(input, gate_inp))`.
    ///
    /// Retorna `None` quando a camada não tem especialista compartilhado.
    #[must_use]
    pub fn shared_gate_scale(&self, input: &[f32]) -> Option<f32> {
        let shared = self.shared.as_ref()?;
        let gate_input: f32 = input.iter().zip(&shared.gate_inp).map(|(a, b)| a * b).sum();
        Some(sigmoid(gate_input))
    }

    /// Soma `scale * down[i]` em `output` (contribuição do compartilhado).
    ///
    /// Mantém a mesma expressão do caminho CPU para que o resultado seja
    /// idêntico bit a bit quando `down` vem do dispositivo.
    pub fn accumulate_shared(&self, output: &mut [f32], down: &[f32], scale: f32) {
        for (slot, value) in output.iter_mut().zip(down) {
            *slot += scale * value;
        }
    }

    /// Preenche `scratch.selected` a partir dos logits do roteador.
    ///
    /// Aplica o mesmo softmax, top-k e normalização de pesos do caminho CPU;
    /// `logits` precisa ter `n_expert` valores (ex.: lidos do dispositivo).
    pub fn select_from_logits(&self, logits: &[f32], scratch: &mut MoeScratch) {
        self.apply_selection(
            logits,
            &mut scratch.probs,
            &mut scratch.order,
            &mut scratch.selected,
        );
    }

    // Softmax, top-k e normalização dos pesos sobre logits já calculados.
    fn apply_selection(
        &self,
        logits: &[f32],
        probs: &mut Vec<f32>,
        order: &mut Vec<usize>,
        selected: &mut Vec<(usize, f32)>,
    ) {
        softmax_into(logits, probs);
        select_top_k(probs, self.n_expert_used, order, selected);
        finalize_weights(selected, self.weight_scale);
    }

    /// Executa apenas os especialistas roteados já selecionados em
    /// `scratch.selected` (gate/up, SwiGLU, down e acúmulo ponderado).
    ///
    /// Zera `output` antes de acumular e não toca no roteador nem no
    /// especialista compartilhado; o chamador deve preencher a seleção com
    /// [`Self::select_from_logits`] e somar o compartilhado depois com
    /// [`Self::accumulate_shared`]. Erros: dimensões, workspace ou backend
    /// incompatíveis.
    pub fn forward_routed(
        &self,
        backend: &dyn Backend,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut MoeScratch,
    ) -> Result<(), ModelError> {
        self.prepare(input, output, scratch)?;
        self.routed(backend, output, scratch)
    }

    /// Acrescenta os pesos que o plano Vulkan usa no decode híbrido: roteador
    /// (denso F32) e especialista compartilhado (`gate`, `up` e `down` Q8_0).
    ///
    /// As pilhas de especialistas roteados ficam de fora: cada token lê apenas
    /// `n_expert_used` deles e o caminho híbrido os executa no CPU.
    pub(crate) fn push_plan_weights<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        out.push(&self.router);
        if let Some(shared) = &self.shared {
            out.push(&shared.gate);
            out.push(&shared.up);
            out.push(&shared.down);
        }
    }

    /// Executa a camada MoE para um token.
    ///
    /// `input` e `output` têm `n_embd` valores F32; `scratch` precisa ser
    /// compatível com esta camada (ver [`MoeScratch::new`]). Somente os
    /// tensores dos especialistas escolhidos são lidos do mmap e passados ao
    /// backend; o especialista compartilhado, se houver, é somado com gate
    /// sigmoide. Erros: dimensões, workspace ou backend incompatíveis.
    pub fn forward(
        &self,
        backend: &dyn Backend,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut MoeScratch,
    ) -> Result<(), ModelError> {
        self.prepare(input, output, scratch)?;
        {
            let _timer = Timer::start(Section::MoeRouter);
            backend.mat_vec(&self.router, &scratch.x, &mut scratch.logits)?;
            let logits = scratch
                .logits
                .as_f32()
                .ok_or(ModelError::InvalidConfig("logits MoE devem ser F32"))?;
            self.apply_selection(
                logits,
                &mut scratch.probs,
                &mut scratch.order,
                &mut scratch.selected,
            );
        }
        self.routed(backend, output, scratch)?;
        if let (Some(shared), Some(shared_scratch)) = (&self.shared, scratch.shared.as_mut()) {
            let _timer = Timer::start(Section::MoeShared);
            let mut products: [(&Tensor, &mut Tensor); 2] = [
                (&shared.gate, &mut shared_scratch.gate),
                (&shared.up, &mut shared_scratch.up),
            ];
            backend.mat_vec_group(&scratch.x, &mut products)?;
            backend.swiglu(
                &shared_scratch.gate,
                &shared_scratch.up,
                &mut shared_scratch.act,
            )?;
            backend.mat_vec(&shared.down, &shared_scratch.act, &mut shared_scratch.down)?;
            let down = shared_scratch
                .down
                .as_f32()
                .ok_or(ModelError::InvalidConfig("saída MoE deve ser F32"))?;
            let scale = self
                .shared_gate_scale(input)
                .ok_or(ModelError::InvalidConfig(
                    "especialista compartilhado ausente",
                ))?;
            self.accumulate_shared(output, down, scale);
        }
        Ok(())
    }

    /// Valida entrada/saída e copia `input` para o `x` do workspace.
    fn prepare(
        &self,
        input: &[f32],
        output: &[f32],
        scratch: &mut MoeScratch,
    ) -> Result<(), ModelError> {
        if input.len() != self.n_embd || output.len() != self.n_embd {
            return Err(ModelError::InvalidConfig(
                "entrada ou saída MoE com dimensão inválida",
            ));
        }
        if !scratch.matches(self) {
            return Err(ModelError::InvalidConfig(
                "workspace MoE incompatível com a camada",
            ));
        }
        scratch
            .x
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("entrada MoE deve ser F32"))?
            .copy_from_slice(input);
        Ok(())
    }

    /// Gate/up, SwiGLU e down dos especialistas roteados em `scratch.selected`.
    fn routed(
        &self,
        backend: &dyn Backend,
        output: &mut [f32],
        scratch: &mut MoeScratch,
    ) -> Result<(), ModelError> {
        let used = scratch.selected.len();
        // Gate e up de todos os especialistas escolhidos usam a mesma entrada:
        // um único `mat_vec_group` deixa o backend distribuir o trabalho, em
        // vez de uma projeção pequena por chamada (que não compensa o pool).
        // O especialista compartilhado fica fora deste grupo: ele é denso
        // (Q8_0) e tornaria o grupo misto, e um grupo misto cai no caminho
        // sequencial por produto no backend CPU.
        {
            let _timer = Timer::start(Section::MoeGateUp);
            let mut products: Vec<(&Tensor, &mut Tensor)> = Vec::with_capacity(2 * used);
            let selected = &scratch.selected;
            let outputs = scratch.gate_used.iter_mut().zip(scratch.up_used.iter_mut());
            for (index, (gate_out, up_out)) in outputs.enumerate() {
                let expert = selected[index].0;
                let gate_weight = self
                    .gate_exps
                    .expert(expert)
                    .ok_or(ModelError::InvalidConfig("especialista fora da pilha"))?;
                let up_weight = self
                    .up_exps
                    .expert(expert)
                    .ok_or(ModelError::InvalidConfig("especialista fora da pilha"))?;
                products.push((gate_weight, gate_out));
                products.push((up_weight, up_out));
            }
            backend.mat_vec_group(&scratch.x, &mut products)?;
        }
        output.fill(0.0);
        {
            let _timer = Timer::start(Section::MoeDown);
            for index in 0..used {
                backend.swiglu(
                    &scratch.gate_used[index],
                    &scratch.up_used[index],
                    &mut scratch.act_used[index],
                )?;
            }
            // Cada `down` tem a própria entrada (a ativação SiLU do
            // especialista), então não entra no grupo de entrada comum; um
            // único `mat_vec_many` distribui os oito produtos no pool.
            let selected = &scratch.selected;
            let act_used = &scratch.act_used;
            let mut products: Vec<(&Tensor, &Tensor, &mut Tensor)> = Vec::with_capacity(used);
            for (index, down_out) in scratch.down_used.iter_mut().enumerate() {
                let (expert, _) = selected[index];
                let down_weight = self
                    .down_exps
                    .expert(expert)
                    .ok_or(ModelError::InvalidConfig("especialista fora da pilha"))?;
                products.push((down_weight, &act_used[index], down_out));
            }
            backend.mat_vec_many(&mut products)?;
            for (index, down) in scratch.down_used.iter().enumerate() {
                let (_, weight) = selected[index];
                let down = down
                    .as_f32()
                    .ok_or(ModelError::InvalidConfig("saída MoE deve ser F32"))?;
                for (slot, value) in output.iter_mut().zip(down) {
                    *slot += weight * value;
                }
            }
        }
        Ok(())
    }
}
