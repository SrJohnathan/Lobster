//! Modelo Maré e controles C0/C1/C2, sobre autograd por tape.
//!
//! Peças: tronco delta com portão (k normalizado L2, estado atualizado em
//! todo token), memória de páginas (IDs de 64 tokens + vetores-resumo,
//! leitura top-8 com recálculo de K/V a partir dos IDs), MoE SwiGLU top-2
//! com balanceamento. Correção e simplicidade antes de desempenho: o MoE
//! calcula todos os especialistas e pondera pelos escolhidos (a conta de
//! bytes ativos é a teórica do plano; esparsidade real de kernel é etapa
//! posterior), e a seleção de páginas é por trecho, sem gradiente na
//! escolha, com gradiente no conteúdo lido.

use lobster_train_autograd::{Tape, Var};
use lobster_train_tensor::Tensor;
use std::collections::HashMap;

/// Variante arquitetural.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// Maré: 3 delta para 1 páginas, MoE.
    Mare,
    /// Controle C0: GPT puro (atenção completa), MLP denso.
    C0Gpt,
    /// Controle C1: só delta, MLP denso.
    C1Delta,
    /// Controle C2: delta + atenção completa periódica, MLP denso.
    C2DeltaAttention,
}

/// Configuração do modelo.
#[derive(Debug, Clone)]
pub struct Config {
    /// Vocabulário.
    pub vocab: usize,
    /// Dimensão.
    pub dim: usize,
    /// Camadas.
    pub layers: usize,
    /// Cabeças do tronco delta / atenção.
    pub heads: usize,
    /// Oculto dos especialistas / MLP.
    pub expert_hidden: usize,
    /// Especialistas por camada (MoE).
    pub experts: usize,
    /// Top-k do MoE.
    pub top_k: usize,
    /// Tokens por página.
    pub page_size: usize,
    /// Páginas lidas por trecho.
    pub page_top: usize,
    /// Vetores-resumo por página.
    pub page_summaries: usize,
    /// Variante.
    pub variant: Variant,
}

impl Config {
    /// Maré-1 do plano: vocab 8192, dim 224, 12 camadas 3 delta:1 páginas.
    pub fn mare_1() -> Self {
        Self {
            vocab: 8192, dim: 224, layers: 12, heads: 4,
            expert_hidden: 160, experts: 4, top_k: 2,
            page_size: 64, page_top: 8, page_summaries: 1,
            variant: Variant::Mare,
        }
    }
    /// Configuração pequena para fumaça e testes.
    pub fn tiny(variant: Variant) -> Self {
        Self {
            vocab: 256, dim: 64, layers: 4, heads: 4,
            expert_hidden: 96, experts: 4, top_k: 2,
            page_size: 16, page_top: 4, page_summaries: 1,
            variant,
        }
    }
    fn layer_kind(&self, layer: usize) -> LayerKind {
        match self.variant {
            Variant::Mare => if layer % 4 == 3 { LayerKind::Page } else { LayerKind::Delta },
            Variant::C0Gpt => LayerKind::Attention,
            Variant::C1Delta => LayerKind::Delta,
            Variant::C2DeltaAttention => {
                if layer % 4 == 3 { LayerKind::Attention } else { LayerKind::Delta }
            }
        }
    }
    fn use_moe(&self) -> bool { self.variant == Variant::Mare }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerKind { Delta, Page, Attention }

/// Parâmetro nomeado.
#[derive(Debug, Clone)]
pub struct Param {
    /// Nome.
    pub name: String,
    /// Forma.
    pub shape: Vec<usize>,
    /// Dados.
    pub data: Vec<f32>,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0.max(1);
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn normal(&mut self) -> f32 {
        // Box-Muller.
        let u1 = ((self.next() >> 40) as f32 / (1u64 << 24) as f32).max(1e-9);
        let u2 = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Modelo Maré ou controle.
pub struct Model {
    /// Configuração.
    pub config: Config,
    /// Parâmetros.
    pub params: Vec<Param>,
    index: HashMap<String, usize>,
}

impl Model {
    /// Cria com inicialização determinística por semente.
    pub fn new(config: Config, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut params: Vec<Param> = Vec::new();
        let mut add = |params: &mut Vec<Param>, name: String, shape: Vec<usize>, scale: f32| {
            let n: usize = shape.iter().product();
            let data = (0..n).map(|_| rng.normal() * scale).collect();
            params.push(Param { name, shape, data });
        };
        let d = config.dim;
        add(&mut params, "emb".into(), vec![config.vocab, d], 0.02);
        for l in 0..config.layers {
            add(&mut params, format!("l{}.norm1", l), vec![1, d], 0.0);
            // norm começa em 1: corrigido abaixo.
            add(&mut params, format!("l{}.norm2", l), vec![1, d], 0.0);
            let s = (1.0 / d as f32).sqrt();
            match config.layer_kind(l) {
                LayerKind::Delta => {
                    for n in ["wq", "wk", "wv", "wo"] {
                        add(&mut params, format!("l{}.{}", l, n), vec![d, d], s);
                    }
                    add(&mut params, format!("l{}.w_alpha", l), vec![d, config.heads], s);
                    add(&mut params, format!("l{}.w_beta", l), vec![d, config.heads], s);
                }
                LayerKind::Page => {
                    for n in ["wq_page", "wk_enc", "wv_enc", "wo_page", "w_summary"] {
                        add(&mut params, format!("l{}.{}", l, n), vec![d, d], s);
                    }
                }
                LayerKind::Attention => {
                    for n in ["wq", "wk", "wv", "wo"] {
                        add(&mut params, format!("l{}.{}", l, n), vec![d, d], s);
                    }
                }
            }
            if config.use_moe() {
                add(&mut params, format!("l{}.router", l), vec![d, config.experts], s);
                for e in 0..config.experts {
                    add(&mut params, format!("l{}.e{}.gate", l, e), vec![d, config.expert_hidden], s);
                    add(&mut params, format!("l{}.e{}.up", l, e), vec![d, config.expert_hidden], s);
                    add(&mut params, format!("l{}.e{}.down", l, e), vec![config.expert_hidden, d],
                        (1.0 / config.expert_hidden as f32).sqrt());
                }
            } else {
                add(&mut params, format!("l{}.mlp.gate", l), vec![d, config.expert_hidden], s);
                add(&mut params, format!("l{}.mlp.up", l), vec![d, config.expert_hidden], s);
                add(&mut params, format!("l{}.mlp.down", l), vec![config.expert_hidden, d],
                    (1.0 / config.expert_hidden as f32).sqrt());
            }
        }
        add(&mut params, "final_norm".into(), vec![1, d], 0.0);
        for p in params.iter_mut() {
            if p.name.contains("norm") {
                for v in p.data.iter_mut() { *v = 1.0; }
            }
        }
        let index = params.iter().enumerate().map(|(i, p)| (p.name.clone(), i)).collect();
        Self { config, params, index }
    }

    /// Contagem real de parâmetros pelo código.
    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.data.len()).sum()
    }
    /// Bytes ativos teóricos por token em f32, pela conta do plano:
    /// tronco inteiro, especialistas top-k, embedding só a linha lida e a
    /// projeção de saída amarrada lida inteira.
    pub fn active_bytes_per_token(&self) -> usize {
        let cfg = &self.config;
        let mut active = cfg.dim; // linha de embedding
        active += cfg.vocab * cfg.dim; // saída amarrada
        for p in &self.params {
            if p.name == "emb" { continue; }
            if p.name.contains(".e") && cfg.use_moe() {
                // Conta só top_k de experts: aproxima pela fração.
                active += p.data.len() * cfg.top_k / cfg.experts;
            } else {
                active += p.data.len();
            }
        }
        active * 4
    }

    fn param_var(&self, tape: &mut Tape, vars: &mut HashMap<String, Var>, name: &str) -> Var {
        if let Some(&v) = vars.get(name) { return v; }
        let p = &self.params[self.index[name]];
        let v = tape.leaf(Tensor::new(p.shape.clone(), p.data.clone()));
        vars.insert(name.to_string(), v);
        v
    }

    /// Forward: ids -> (logits, perda auxiliar de balanceamento).
    /// Devolve também as variáveis dos parâmetros para o backward.
    pub fn forward(
        &self,
        tape: &mut Tape,
        ids: &[u32],
    ) -> (Var, Var, HashMap<String, Var>) {
        let cfg = &self.config;
        let d = cfg.dim;
        let t_len = ids.len();
        let mut vars: HashMap<String, Var> = HashMap::new();
        let emb = self.param_var(tape, &mut vars, "emb");
        let idx: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
        let mut x = tape.gather_rows(emb, &idx);
        let mut aux_total: Option<Var> = None;

        for l in 0..cfg.layers {
            let norm1 = self.param_var(tape, &mut vars, &format!("l{}.norm1", l));
            let h = tape.rms_norm(x, norm1, 1e-5);
            let mixed = match cfg.layer_kind(l) {
                LayerKind::Delta => self.delta_layer(tape, &mut vars, l, h),
                LayerKind::Page => self.page_layer(tape, &mut vars, l, h, ids, emb),
                LayerKind::Attention => self.attention_layer(tape, &mut vars, l, h),
            };
            x = tape.add(x, mixed);
            let norm2 = self.param_var(tape, &mut vars, &format!("l{}.norm2", l));
            let h2 = tape.rms_norm(x, norm2, 1e-5);
            let (ffn, aux) = if cfg.use_moe() {
                let (o, a) = self.moe_layer(tape, &mut vars, l, h2);
                (o, Some(a))
            } else {
                (self.mlp(tape, &mut vars, &format!("l{}.mlp", l), h2), None)
            };
            if let Some(a) = aux {
                aux_total = Some(match aux_total {
                    None => a,
                    Some(prev) => tape.add(prev, a),
                });
            }
            x = tape.add(x, ffn);
            let _ = t_len;
        }
        let final_norm = self.param_var(tape, &mut vars, "final_norm");
        let x = tape.rms_norm(x, final_norm, 1e-5);
        let emb_t = tape.transpose(emb);
        let logits = tape.matmul(x, emb_t);
        let aux = aux_total.unwrap_or_else(|| tape.constant(Tensor::scalar(0.0)));
        let _ = d;
        (logits, aux, vars)
    }

    fn linear(&self, tape: &mut Tape, vars: &mut HashMap<String, Var>, x: Var, name: &str) -> Var {
        let w = self.param_var(tape, vars, name);
        tape.matmul(x, w)
    }

    fn delta_layer(&self, tape: &mut Tape, vars: &mut HashMap<String, Var>, l: usize, h: Var) -> Var {
        let cfg = &self.config;
        let (d, heads) = (cfg.dim, cfg.heads);
        let hd = d / heads;
        let t_len = tape.data(h).rows();
        let q = self.linear(tape, vars, h, &format!("l{}.wq", l));
        let k = self.linear(tape, vars, h, &format!("l{}.wk", l));
        let v = self.linear(tape, vars, h, &format!("l{}.wv", l));
        let alpha_lin = self.linear(tape, vars, h, &format!("l{}.w_alpha", l));
        let alpha = tape.sigmoid(alpha_lin);
        let beta_lin = self.linear(tape, vars, h, &format!("l{}.w_beta", l));
        let beta = tape.sigmoid(beta_lin);
        let mut head_outs: Vec<Var> = Vec::new();
        for head in 0..heads {
            let qh = tape.slice_cols(q, head * hd, (head + 1) * hd);
            let kh = tape.slice_cols(k, head * hd, (head + 1) * hd);
            let kh = tape.l2_normalize_rows(kh);
            let vh = tape.slice_cols(v, head * hd, (head + 1) * hd);
            let mut state = tape.constant(Tensor::zeros(vec![hd, hd]));
            let eye = tape.constant(Tensor::new(
                vec![hd, hd],
                (0..hd * hd).map(|i| if i / hd == i % hd { 1.0 } else { 0.0 }).collect(),
            ));
            let mut outs: Vec<Var> = Vec::new();
            for t in 0..t_len {
                // Estado atualizado em todo token, sem exceção.
                let kt = tape.slice_rows(kh, t, t + 1); // [1, hd]
                let vt = tape.slice_rows(vh, t, t + 1);
                let qt = tape.slice_rows(qh, t, t + 1);
                let a_row = tape.slice_rows(alpha, t, t + 1);
                let a = tape.slice_cols(a_row, head, head + 1);
                let b_row = tape.slice_rows(beta, t, t + 1);
                let b = tape.slice_cols(b_row, head, head + 1);
                let kt_t = tape.transpose(kt); // [hd, 1]
                let kk = tape.matmul(kt_t, kt); // [hd, hd]
                let kk = tape.mul(kk, b);
                let neg = tape.scale(kk, -1.0);
                let m = tape.add(eye, neg);
                let s2 = tape.matmul(state, m);
                let s2 = tape.mul(s2, a);
                let vt_t = tape.transpose(vt);
                let upd = tape.matmul(vt_t, kt);
                let upd = tape.mul(upd, b);
                state = tape.add(s2, upd);
                let qt_t = tape.transpose(qt);
                let o = tape.matmul(state, qt_t); // [hd, 1]
                let o = tape.transpose(o);
                let o = tape.scale(o, 1.0 / (hd as f32).sqrt());
                outs.push(o);
            }
            head_outs.push(tape.concat_rows(&outs));
        }
        let concat = tape.concat_cols(&head_outs);
        self.linear(tape, vars, concat, &format!("l{}.wo", l))
    }

    fn attention_layer(&self, tape: &mut Tape, vars: &mut HashMap<String, Var>, l: usize, h: Var) -> Var {
        let cfg = &self.config;
        let t_len = tape.data(h).rows();
        let q = self.linear(tape, vars, h, &format!("l{}.wq", l));
        let k = self.linear(tape, vars, h, &format!("l{}.wk", l));
        let v = self.linear(tape, vars, h, &format!("l{}.wv", l));
        let kt = tape.transpose(k);
        let scores = tape.matmul(q, kt);
        let scores = tape.scale(scores, 1.0 / (cfg.dim as f32).sqrt());
        let mut mask = vec![0.0f32; t_len * t_len];
        for i in 0..t_len {
            for j in 0..t_len {
                if j > i { mask[i * t_len + j] = -1e9; }
            }
        }
        let mask = tape.constant(Tensor::new(vec![t_len, t_len], mask));
        let scores = tape.add(scores, mask);
        let attn = tape.softmax_rows(scores);
        let out = tape.matmul(attn, v);
        self.linear(tape, vars, out, &format!("l{}.wo", l))
    }

    fn page_layer(
        &self,
        tape: &mut Tape,
        vars: &mut HashMap<String, Var>,
        l: usize,
        h: Var,
        ids: &[u32],
        emb: Var,
    ) -> Var {
        let cfg = &self.config;
        let (d, ps) = (cfg.dim, cfg.page_size);
        let t_len = ids.len();
        let q = self.linear(tape, vars, h, &format!("l{}.wq_page", l));
        let mut chunk_outs: Vec<Var> = Vec::new();
        let mut start = 0usize;
        while start < t_len {
            let end = (start + ps).min(t_len);
            let n_pages = start / ps;
            if n_pages == 0 {
                // Nenhuma página fechada ainda: trecho atual é do estado delta.
                chunk_outs.push(tape.constant(Tensor::zeros(vec![end - start, d])));
                start = end;
                continue;
            }
            // Resumos das páginas fechadas a partir dos embeddings dos IDs.
            let mut summaries: Vec<Var> = Vec::new();
            for p in 0..n_pages {
                let page_ids: Vec<usize> = ids[p * ps..(p + 1) * ps]
                    .iter().map(|&i| i as usize).collect();
                let page_emb = tape.gather_rows(emb, &page_ids);
                let ones = tape.constant(Tensor::full(vec![1, ps], 1.0 / ps as f32));
                summaries.push(tape.matmul(ones, page_emb)); // [1, d]
            }
            let summaries = tape.concat_rows(&summaries);
            let keys = self.linear(tape, vars, summaries, &format!("l{}.w_summary", l));
            let q_chunk = tape.slice_rows(q, start, end);
            let keys_t = tape.transpose(keys);
            let scores = tape.matmul(q_chunk, keys_t);
            // Seleção top-8 por trecho (sem gradiente na escolha).
            let score_data = tape.data(scores).clone();
            let mut page_score = vec![0.0f32; n_pages];
            for i in 0..score_data.rows() {
                for p in 0..n_pages {
                    page_score[p] += score_data.data[i * n_pages + p];
                }
            }
            let mut order: Vec<usize> = (0..n_pages).collect();
            order.sort_by(|&a, &b| page_score[b].partial_cmp(&page_score[a]).unwrap());
            let chosen: Vec<usize> = order.into_iter().take(cfg.page_top.min(n_pages)).collect();
            // Recalcula K/V dos IDs das páginas escolhidas.
            let mut token_idx: Vec<usize> = Vec::new();
            for &p in &chosen {
                for &id in &ids[p * ps..(p + 1) * ps] {
                    token_idx.push(id as usize);
                }
            }
            let page_emb = tape.gather_rows(emb, &token_idx);
            let kk = self.linear(tape, vars, page_emb, &format!("l{}.wk_enc", l));
            let vv = self.linear(tape, vars, page_emb, &format!("l{}.wv_enc", l));
            let kk_t = tape.transpose(kk);
            let attn_scores = tape.matmul(q_chunk, kk_t);
            let attn_scores = tape.scale(attn_scores, 1.0 / (d as f32).sqrt());
            let attn = tape.softmax_rows(attn_scores);
            let out = tape.matmul(attn, vv);
            chunk_outs.push(self.linear(tape, vars, out, &format!("l{}.wo_page", l)));
            start = end;
        }
        tape.concat_rows(&chunk_outs)
    }

    fn mlp(&self, tape: &mut Tape, vars: &mut HashMap<String, Var>, prefix: &str, h: Var) -> Var {
        let gate = self.linear(tape, vars, h, &format!("{}.gate", prefix));
        let gate = tape.silu(gate);
        let up = self.linear(tape, vars, h, &format!("{}.up", prefix));
        let act = tape.mul(gate, up);
        self.linear(tape, vars, act, &format!("{}.down", prefix))
    }

    fn moe_layer(
        &self,
        tape: &mut Tape,
        vars: &mut HashMap<String, Var>,
        l: usize,
        h: Var,
    ) -> (Var, Var) {
        let cfg = &self.config;
        let t_len = tape.data(h).rows();
        let router_logits = self.linear(tape, vars, h, &format!("l{}.router", l));
        let probs = tape.softmax_rows(router_logits);
        // Máscara top-k por token a partir dos dados (escolha sem gradiente).
        let pdata = tape.data(probs).clone();
        let mut mask = vec![0.0f32; t_len * cfg.experts];
        let mut frac = vec![0.0f32; cfg.experts];
        for i in 0..t_len {
            let mut order: Vec<usize> = (0..cfg.experts).collect();
            order.sort_by(|&a, &b| {
                pdata.data[i * cfg.experts + b].partial_cmp(&pdata.data[i * cfg.experts + a]).unwrap()
            });
            for &e in order.iter().take(cfg.top_k) {
                mask[i * cfg.experts + e] = 1.0;
                frac[e] += 1.0 / (t_len * cfg.top_k) as f32;
            }
        }
        let mask_v = tape.constant(Tensor::new(vec![t_len, cfg.experts], mask));
        let weights = tape.mul(probs, mask_v);
        // Renormaliza os pesos escolhidos por linha.
        let ones_col = tape.constant(Tensor::full(vec![cfg.experts, 1], 1.0));
        let row_sum = tape.matmul(weights, ones_col);
        let weights = tape.div(weights, row_sum);
        // Balanceamento: E * soma(frac_e * prob_media_e).
        let ones_row = tape.constant(Tensor::full(vec![1, t_len], 1.0 / t_len as f32));
        let mean_prob = tape.matmul(ones_row, probs);
        let frac_v = tape.constant(Tensor::new(vec![1, cfg.experts], frac));
        let bal = tape.mul(mean_prob, frac_v);
        let bal_sum = tape.sum_all(bal);
        let aux = tape.scale(bal_sum, cfg.experts as f32);

        let mut out: Option<Var> = None;
        for e in 0..cfg.experts {
            let expert_out = self.mlp(tape, vars, &format!("l{}.e{}", l, e), h);
            let w = tape.slice_cols(weights, e, e + 1);
            let weighted = tape.mul(expert_out, w);
            out = Some(match out {
                None => weighted,
                Some(prev) => tape.add(prev, weighted),
            });
        }
        (out.unwrap(), aux)
    }

    /// Perda de linguagem + balanceamento, com backward opcional.
    /// Retorna (perda, gradientes alinhados com `params` se `backward`).
    pub fn loss_and_grads(&self, ids: &[u32], backward: bool) -> (f32, Vec<Vec<f32>>) {
        let mut tape = Tape::new();
        let (logits, aux, vars) = self.forward(&mut tape, ids);
        let pred = tape.slice_rows(logits, 0, ids.len() - 1);
        let targets: Vec<usize> = ids[1..].iter().map(|&i| i as usize).collect();
        let ce = tape.cross_entropy(pred, &targets);
        let aux_scaled = tape.scale(aux, 0.01);
        let loss = tape.add(ce, aux_scaled);
        let value = tape.data(loss).item();
        if !backward {
            return (value, Vec::new());
        }
        tape.backward(loss);
        let grads = self.params.iter().map(|p| {
            match vars.get(&p.name) {
                Some(&v) => tape.grad(v).data.clone(),
                None => vec![0.0; p.data.len()],
            }
        }).collect();
        (value, grads)
    }

    /// Geração gulosa recalculando o contexto inteiro a cada token
    /// (simples e correto; estado incremental é otimização posterior).
    pub fn generate_greedy(&self, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut ids = prompt.to_vec();
        for _ in 0..n {
            let mut tape = Tape::new();
            let (logits, _, _) = self.forward(&mut tape, &ids);
            let l = tape.data(logits);
            let last = &l.data[(l.rows() - 1) * l.cols()..];
            let next = last.iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32).unwrap_or(0);
            ids.push(next);
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mare1_contagem_de_parametros() {
        let m = Model::new(Config::mare_1(), 1);
        let n = m.param_count();
        assert!(n > 9_000_000 && n < 10_500_000, "Maré-1 com {} parâmetros", n);
    }
    #[test]
    fn forward_todas_variantes() {
        for variant in [Variant::Mare, Variant::C0Gpt, Variant::C1Delta, Variant::C2DeltaAttention] {
            let m = Model::new(Config::tiny(variant), 7);
            let ids: Vec<u32> = (0..40u32).map(|i| (i * 37) % 256).collect();
            let (loss, grads) = m.loss_and_grads(&ids, true);
            assert!(loss.is_finite(), "{:?} perda {}", variant, loss);
            assert_eq!(grads.len(), m.params.len());
            let gnorm: f32 = grads.iter().flat_map(|g| g.iter()).map(|x| x * x).sum::<f32>().sqrt();
            assert!(gnorm > 0.0 && gnorm.is_finite(), "{:?} norma {}", variant, gnorm);
        }
    }
    #[test]
    fn geracao_gulosa() {
        let m = Model::new(Config::tiny(Variant::Mare), 3);
        let out = m.generate_greedy(&[65, 66, 67], 5);
        assert_eq!(out.len(), 8);
    }
}
