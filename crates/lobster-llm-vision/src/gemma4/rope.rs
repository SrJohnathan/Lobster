//! Tabela de senos e cossenos do RoPE bidimensional do ViT Gemma 4.
//!
//! As frequências dependem apenas da dimensão da cabeça e o ângulo apenas da
//! posição da grade. A tabela é montada uma vez por encode e reutilizada em
//! todas as cabeças e camadas, evitando `powf` e `sin_cos` por elemento.

use super::Config;

/// Senos e cossenos pré-calculados para as posições X e Y da grade.
pub(super) struct RopeTable {
    cos_x: Vec<f32>,
    sin_x: Vec<f32>,
    cos_y: Vec<f32>,
    sin_y: Vec<f32>,
    half: usize,
    gx: usize,
}

impl RopeTable {
    /// Monta a tabela para uma grade `gx × gy` e a dimensão de cabeça do modelo.
    pub(super) fn new(cfg: &Config, gx: usize, gy: usize) -> Self {
        let dim = cfg.width / cfg.heads;
        // Cada eixo rotaciona `dim / 2` dimensões em `dim / 4` pares.
        let half = dim / 4;
        let (cos_x, sin_x) = Self::axis_table(gx, half);
        let (cos_y, sin_y) = Self::axis_table(gy, half);
        Self {
            cos_x,
            sin_x,
            cos_y,
            sin_y,
            half,
            gx,
        }
    }

    // Frequências do eixo: `posicao * 100^(-i/half)`, na mesma ordem do
    // caminho escalar original.
    fn axis_table(positions: usize, half: usize) -> (Vec<f32>, Vec<f32>) {
        let mut cos = Vec::with_capacity(positions * half);
        let mut sin = Vec::with_capacity(positions * half);
        let mut freq = Vec::with_capacity(half);
        for i in 0..half {
            freq.push(100.0_f32.powf(-(i as f32) / half as f32));
        }
        for position in 0..positions {
            for &f in &freq {
                let (s, c) = (position as f32 * f).sin_cos();
                cos.push(c);
                sin.push(s);
            }
        }
        (cos, sin)
    }

    /// Aplica a rotação 2D no lugar a uma cabeça do token `token`.
    pub(super) fn apply_head(&self, head: &mut [f32], token: usize) {
        let part = head.len() / 2;
        let half = self.half;
        let (x_part, y_part) = head.split_at_mut(part);
        Self::rotate(x_part, token % self.gx, &self.cos_x, &self.sin_x, half);
        Self::rotate(y_part, token / self.gx, &self.cos_y, &self.sin_y, half);
    }

    // Rotaciona os pares `(i, i + half)` com os senos/cossenos da posição.
    fn rotate(part: &mut [f32], position: usize, cos: &[f32], sin: &[f32], half: usize) {
        let base = position * half;
        for i in 0..half {
            let c = cos[base + i];
            let s = sin[base + i];
            let (a, b) = (part[i], part[i + half]);
            part[i] = a * c - b * s;
            part[i + half] = a * s + b * c;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A tabela precisa bater com o cálculo escalar original por elemento.
    #[test]
    fn tabela_bate_com_calculo_escalar() {
        let cfg = Config {
            patch: 16,
            width: 32,
            heads: 2,
            ffn: 64,
            blocks: 1,
            merge: 1,
            eps: 1e-6,
            mean: [0.0; 3],
            std: [1.0; 3],
            output: 16,
        };
        let (gx, gy) = (4, 3);
        let table = RopeTable::new(&cfg, gx, gy);
        let dim = cfg.width / cfg.heads;
        let half = dim / 4;
        for token in 0..gx * gy {
            let original: Vec<f32> = (0..dim).map(|i| i as f32 * 0.05 - 0.3).collect();
            let mut head = original.clone();
            table.apply_head(&mut head, token);
            for axis in 0..2 {
                let position = if axis == 0 { token % gx } else { token / gx };
                let base = axis * (dim / 2);
                for i in 0..half {
                    let angle = position as f32 * 100.0_f32.powf(-(i as f32) / half as f32);
                    let (s, c) = angle.sin_cos();
                    let (a, b) = (original[base + i], original[base + i + half]);
                    assert!((head[base + i] - (a * c - b * s)).abs() < 1e-5);
                    assert!((head[base + i + half] - (a * s + b * c)).abs() < 1e-5);
                }
            }
        }
    }
}
