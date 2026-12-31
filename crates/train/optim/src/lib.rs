//! AdamW com clipping global e schedule simples.

/// Hiperparâmetros do AdamW.
#[derive(Debug, Clone)]
pub struct AdamWConfig {
    /// Taxa de aprendizado.
    pub lr: f32,
    /// Beta1.
    pub beta1: f32,
    /// Beta2.
    pub beta2: f32,
    /// Epsilon.
    pub eps: f32,
    /// Decaimento de peso desacoplado.
    pub weight_decay: f32,
    /// Norma global máxima do gradiente (0 desliga).
    pub clip_norm: f32,
}
impl Default for AdamWConfig {
    fn default() -> Self {
        Self { lr: 3e-3, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.0, clip_norm: 1.0 }
    }
}

/// Estado do AdamW sobre uma lista de tensores de parâmetros.
pub struct AdamW {
    cfg: AdamWConfig,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step: usize,
}

impl AdamW {
    /// Novo otimizador para parâmetros com os tamanhos dados.
    pub fn new(cfg: AdamWConfig, sizes: &[usize]) -> Self {
        Self {
            cfg,
            m: sizes.iter().map(|&n| vec![0.0; n]).collect(),
            v: sizes.iter().map(|&n| vec![0.0; n]).collect(),
            step: 0,
        }
    }
    /// Passo atual.
    pub fn step_count(&self) -> usize { self.step }
    /// Ajusta a taxa (schedule externo: warmup/cosseno).
    pub fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }

    /// Um passo: recebe parâmetros e gradientes, atualiza no lugar.
    /// Retorna a norma global do gradiente antes do clipping.
    pub fn step(&mut self, params: &mut [Vec<f32>], grads: &[Vec<f32>]) -> f32 {
        assert_eq!(params.len(), grads.len());
        let norm: f32 = grads.iter().flat_map(|g| g.iter()).map(|x| x * x).sum::<f32>().sqrt();
        let clip = if self.cfg.clip_norm > 0.0 && norm > self.cfg.clip_norm {
            self.cfg.clip_norm / norm
        } else {
            1.0
        };
        self.step += 1;
        let (b1, b2) = (self.cfg.beta1, self.cfg.beta2);
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        for (pi, (p, g)) in params.iter_mut().zip(grads.iter()).enumerate() {
            for i in 0..p.len() {
                let grad = g[i] * clip;
                self.m[pi][i] = b1 * self.m[pi][i] + (1.0 - b1) * grad;
                self.v[pi][i] = b2 * self.v[pi][i] + (1.0 - b2) * grad * grad;
                let mhat = self.m[pi][i] / bc1;
                let vhat = self.v[pi][i] / bc2;
                p[i] -= self.cfg.lr * (mhat / (vhat.sqrt() + self.cfg.eps)
                    + self.cfg.weight_decay * p[i]);
            }
        }
        norm
    }
}

/// Schedule: warmup linear e decaimento cosseno até 10% do pico.
pub fn lr_schedule(step: usize, total: usize, warmup: usize, peak: f32) -> f32 {
    if step < warmup {
        peak * (step + 1) as f32 / warmup.max(1) as f32
    } else {
        let t = (step - warmup) as f32 / (total.saturating_sub(warmup)).max(1) as f32;
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * t.min(1.0)).cos());
        peak * (0.1 + 0.9 * cos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adamw_minimiza_quadratica() {
        let mut params = vec![vec![3.0f32, -2.0]];
        let mut opt = AdamW::new(AdamWConfig { lr: 0.1, ..Default::default() }, &[2]);
        for _ in 0..200 {
            let grads = vec![params[0].iter().map(|x| 2.0 * x).collect::<Vec<_>>()];
            opt.step(&mut params, &grads);
        }
        assert!(params[0][0].abs() < 0.05 && params[0][1].abs() < 0.05);
    }
}
