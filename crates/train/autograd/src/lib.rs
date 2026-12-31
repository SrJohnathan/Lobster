//! Autograd por tape (reverse-mode) sobre tensores f32 densos.
//!
//! Nós são criados depois dos pais, então o backward é varrer a tape em
//! ordem reversa acumulando gradientes. Verificado por diferenças finitas
//! nos testes.

use lobster_train_tensor::{sigmoid, silu, Tensor};

/// Identificador de variável na tape.
pub type Var = usize;

#[derive(Debug, Clone)]
enum Op {
    Leaf,
    Add(Var, Var),
    Mul(Var, Var),
    Div(Var, Var),
    MatMul(Var, Var),
    Transpose(Var),
    Reshape(Var, Vec<usize>),
    SliceRows(Var, usize, usize),
    SliceCols(Var, usize, usize),
    ConcatRows(Vec<Var>),
    ConcatCols(Vec<Var>),
    GatherRows(Var, Vec<usize>),
    SoftmaxRows(Var),
    Sigmoid(Var),
    Silu(Var),
    Scale(Var, f32),
    SumAll(Var),
    CrossEntropy(Var, Vec<usize>),
    RmsNorm(Var, Var, f32),
    L2NormalizeRows(Var),
}

struct Node {
    data: Tensor,
    grad: Tensor,
    op: Op,
}

/// Tape de diferenciação automática.
#[derive(Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    /// Tape vazia.
    pub fn new() -> Self { Self::default() }
    fn push(&mut self, data: Tensor, op: Op) -> Var {
        let grad = Tensor::zeros(data.shape.clone());
        self.nodes.push(Node { data, grad, op });
        self.nodes.len() - 1
    }
    /// Folha diferenciável (parâmetro ou entrada).
    pub fn leaf(&mut self, data: Tensor) -> Var { self.push(data, Op::Leaf) }
    /// Constante (mesma coisa que folha; gradiente é ignorado).
    pub fn constant(&mut self, data: Tensor) -> Var { self.push(data, Op::Leaf) }
    /// Dados de uma variável.
    pub fn data(&self, v: Var) -> &Tensor { &self.nodes[v].data }
    /// Gradiente acumulado de uma variável.
    pub fn grad(&self, v: Var) -> &Tensor { &self.nodes[v].grad }

    /// Soma com broadcast.
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let d = self.nodes[a].data.add(&self.nodes[b].data);
        self.push(d, Op::Add(a, b))
    }
    /// Multiplicação elemento a elemento com broadcast.
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let d = self.nodes[a].data.mul(&self.nodes[b].data);
        self.push(d, Op::Mul(a, b))
    }
    /// Divisão elemento a elemento com broadcast.
    pub fn div(&mut self, a: Var, b: Var) -> Var {
        let d = self.nodes[a].data.div(&self.nodes[b].data);
        self.push(d, Op::Div(a, b))
    }
    /// Produto matricial.
    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        let d = self.nodes[a].data.matmul(&self.nodes[b].data);
        self.push(d, Op::MatMul(a, b))
    }
    /// Transposta.
    pub fn transpose(&mut self, a: Var) -> Var {
        let d = self.nodes[a].data.transpose();
        self.push(d, Op::Transpose(a))
    }
    /// Nova forma.
    pub fn reshape(&mut self, a: Var, shape: Vec<usize>) -> Var {
        let old = self.nodes[a].data.shape.clone();
        let d = self.nodes[a].data.reshape(shape);
        self.push(d, Op::Reshape(a, old))
    }
    /// Fatia de linhas.
    pub fn slice_rows(&mut self, a: Var, start: usize, end: usize) -> Var {
        let d = self.nodes[a].data.slice_rows(start, end);
        self.push(d, Op::SliceRows(a, start, end))
    }
    /// Fatia de colunas.
    pub fn slice_cols(&mut self, a: Var, start: usize, end: usize) -> Var {
        let d = self.nodes[a].data.slice_cols(start, end);
        self.push(d, Op::SliceCols(a, start, end))
    }
    /// Concatena linhas.
    pub fn concat_rows(&mut self, parts: &[Var]) -> Var {
        let ts: Vec<Tensor> = parts.iter().map(|&p| self.nodes[p].data.clone()).collect();
        self.push(Tensor::concat_rows(&ts), Op::ConcatRows(parts.to_vec()))
    }
    /// Concatena colunas.
    pub fn concat_cols(&mut self, parts: &[Var]) -> Var {
        let ts: Vec<Tensor> = parts.iter().map(|&p| self.nodes[p].data.clone()).collect();
        self.push(Tensor::concat_cols(&ts), Op::ConcatCols(parts.to_vec()))
    }
    /// Coleta linhas por índice.
    pub fn gather_rows(&mut self, a: Var, indices: &[usize]) -> Var {
        let d = self.nodes[a].data.gather_rows(indices);
        self.push(d, Op::GatherRows(a, indices.to_vec()))
    }
    /// Softmax por linha.
    pub fn softmax_rows(&mut self, a: Var) -> Var {
        let d = self.nodes[a].data.softmax_rows();
        self.push(d, Op::SoftmaxRows(a))
    }
    /// Sigmoid.
    pub fn sigmoid(&mut self, a: Var) -> Var {
        let d = self.nodes[a].data.map(sigmoid);
        self.push(d, Op::Sigmoid(a))
    }
    /// SiLU.
    pub fn silu(&mut self, a: Var) -> Var {
        let d = self.nodes[a].data.map(silu);
        self.push(d, Op::Silu(a))
    }
    /// Escala por constante.
    pub fn scale(&mut self, a: Var, s: f32) -> Var {
        let d = self.nodes[a].data.scale(s);
        self.push(d, Op::Scale(a, s))
    }
    /// Soma de todos os elementos, escalar.
    pub fn sum_all(&mut self, a: Var) -> Var {
        let d = Tensor::scalar(self.nodes[a].data.sum());
        self.push(d, Op::SumAll(a))
    }
    /// Média de todos os elementos, escalar.
    pub fn mean_all(&mut self, a: Var) -> Var {
        let n = self.nodes[a].data.numel() as f32;
        let s = self.sum_all(a);
        self.scale(s, 1.0 / n)
    }
    /// Entropia cruzada média por linha contra alvos.
    pub fn cross_entropy(&mut self, logits: Var, targets: &[usize]) -> Var {
        let l = &self.nodes[logits].data;
        assert_eq!(l.rows(), targets.len());
        let p = l.softmax_rows();
        let mut loss = 0.0;
        for (i, &t) in targets.iter().enumerate() {
            loss -= p.data[i * p.cols() + t].max(1e-12).ln();
        }
        loss /= targets.len() as f32;
        self.push(Tensor::scalar(loss), Op::CrossEntropy(logits, targets.to_vec()))
    }
    /// RMSNorm por linha com peso por coluna.
    pub fn rms_norm(&mut self, x: Var, w: Var, eps: f32) -> Var {
        let (xd, wd) = (&self.nodes[x].data, &self.nodes[w].data);
        let (r, c) = (xd.rows(), xd.cols());
        let mut out = vec![0.0; r * c];
        for i in 0..r {
            let row = &xd.data[i * c..(i + 1) * c];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / c as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for j in 0..c { out[i * c + j] = row[j] * inv * wd.data[j]; }
        }
        self.push(Tensor::new(vec![r, c], out), Op::RmsNorm(x, w, eps))
    }
    /// Normaliza cada linha para norma L2 igual a 1.
    pub fn l2_normalize_rows(&mut self, a: Var) -> Var {
        let d = &self.nodes[a].data;
        let (r, c) = (d.rows(), d.cols());
        let mut out = vec![0.0; r * c];
        for i in 0..r {
            let row = &d.data[i * c..(i + 1) * c];
            let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            for j in 0..c { out[i * c + j] = row[j] / n; }
        }
        self.push(Tensor::new(vec![r, c], out), Op::L2NormalizeRows(a))
    }

    fn accum(&mut self, v: Var, g: Tensor) {
        let node = &mut self.nodes[v];
        assert_eq!(node.grad.shape, g.shape, "grad shape em {}", v);
        for (a, b) in node.grad.data.iter_mut().zip(g.data.iter()) { *a += b; }
    }

    /// Backward a partir de uma perda escalar.
    pub fn backward(&mut self, loss: Var) {
        assert_eq!(self.nodes[loss].data.numel(), 1, "perda deve ser escalar");
        let shape = self.nodes[loss].data.shape.clone();
        self.accum(loss, Tensor::full(shape, 1.0));
        for idx in (0..self.nodes.len()).rev() {
            let op = self.nodes[idx].op.clone();
            let g = self.nodes[idx].grad.clone();
            if g.data.iter().all(|v| *v == 0.0) && !matches!(op, Op::Leaf) {
                // Ainda pode haver gradiente zero legítimo; pular é seguro.
                continue;
            }
            match op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    let ga = g.reduce_broadcast(&self.nodes[a].data.shape.clone());
                    let gb = g.reduce_broadcast(&self.nodes[b].data.shape.clone());
                    self.accum(a, ga);
                    self.accum(b, gb);
                }
                Op::Mul(a, b) => {
                    let ga = g.mul(&self.nodes[b].data)
                        .reduce_broadcast(&self.nodes[a].data.shape.clone());
                    let gb = g.mul(&self.nodes[a].data)
                        .reduce_broadcast(&self.nodes[b].data.shape.clone());
                    self.accum(a, ga);
                    self.accum(b, gb);
                }
                Op::Div(a, b) => {
                    let bd = self.nodes[b].data.clone();
                    let ga = g.div(&bd).reduce_broadcast(&self.nodes[a].data.shape.clone());
                    let gb = g.mul(&self.nodes[a].data).div(&bd.mul(&bd)).scale(-1.0)
                        .reduce_broadcast(&self.nodes[b].data.shape.clone());
                    self.accum(a, ga);
                    self.accum(b, gb);
                }
                Op::MatMul(a, b) => {
                    let ga = g.matmul(&self.nodes[b].data.transpose());
                    let gb = self.nodes[a].data.transpose().matmul(&g);
                    self.accum(a, ga);
                    self.accum(b, gb);
                }
                Op::Transpose(a) => {
                    let ga = g.transpose();
                    self.accum(a, ga);
                }
                Op::Reshape(a, old) => {
                    let ga = g.reshape(old);
                    self.accum(a, ga);
                }
                Op::SliceRows(a, start, _end) => {
                    let shape = self.nodes[a].data.shape.clone();
                    let mut ga = Tensor::zeros(shape);
                    let c = ga.cols();
                    ga.data[start * c..start * c + g.data.len()].copy_from_slice(&g.data);
                    self.accum(a, ga);
                }
                Op::SliceCols(a, start, end) => {
                    let shape = self.nodes[a].data.shape.clone();
                    let mut ga = Tensor::zeros(shape);
                    let c = ga.cols();
                    for i in 0..g.rows() {
                        ga.data[i * c + start..i * c + end]
                            .copy_from_slice(&g.data[i * g.cols()..(i + 1) * g.cols()]);
                    }
                    self.accum(a, ga);
                }
                Op::ConcatRows(parts) => {
                    let mut off = 0;
                    for p in parts {
                        let r = self.nodes[p].data.rows();
                        let gp = g.slice_rows(off, off + r);
                        off += r;
                        self.accum(p, gp);
                    }
                }
                Op::ConcatCols(parts) => {
                    let mut off = 0;
                    for p in parts {
                        let c = self.nodes[p].data.cols();
                        let gp = g.slice_cols(off, off + c);
                        off += c;
                        self.accum(p, gp);
                    }
                }
                Op::GatherRows(a, indices) => {
                    let shape = self.nodes[a].data.shape.clone();
                    let mut ga = Tensor::zeros(shape);
                    let c = ga.cols();
                    for (row, &i) in indices.iter().enumerate() {
                        for j in 0..c { ga.data[i * c + j] += g.data[row * c + j]; }
                    }
                    self.accum(a, ga);
                }
                Op::SoftmaxRows(a) => {
                    let y = self.nodes[idx].data.clone();
                    let (r, c) = (y.rows(), y.cols());
                    let mut ga = vec![0.0; r * c];
                    for i in 0..r {
                        let dot: f32 = (0..c).map(|j| g.data[i * c + j] * y.data[i * c + j]).sum();
                        for j in 0..c {
                            ga[i * c + j] = y.data[i * c + j] * (g.data[i * c + j] - dot);
                        }
                    }
                    self.accum(a, Tensor::new(vec![r, c], ga));
                }
                Op::Sigmoid(a) => {
                    let y = self.nodes[idx].data.clone();
                    let ga = g.mul(&y).mul(&y.map(|v| 1.0 - v));
                    self.accum(a, ga);
                }
                Op::Silu(a) => {
                    let x = self.nodes[a].data.clone();
                    let ga = g.mul(&x.map(|v| {
                        let s = sigmoid(v);
                        s * (1.0 + v * (1.0 - s))
                    }));
                    self.accum(a, ga);
                }
                Op::Scale(a, s) => {
                    let ga = g.scale(s);
                    self.accum(a, ga);
                }
                Op::SumAll(a) => {
                    let shape = self.nodes[a].data.shape.clone();
                    self.accum(a, Tensor::full(shape, g.item()));
                }
                Op::CrossEntropy(logits, targets) => {
                    let l = self.nodes[logits].data.clone();
                    let mut p = l.softmax_rows();
                    let n = targets.len() as f32;
                    for (i, &t) in targets.iter().enumerate() {
                        let c = p.cols(); p.data[i * c + t] -= 1.0;
                    }
                    let ga = p.scale(g.item() / n);
                    self.accum(logits, ga);
                }
                Op::RmsNorm(x, w, eps) => {
                    let xd = self.nodes[x].data.clone();
                    let wd = self.nodes[w].data.clone();
                    let (r, c) = (xd.rows(), xd.cols());
                    let mut gx = vec![0.0; r * c];
                    let mut gw = vec![0.0; c];
                    for i in 0..r {
                        let row = &xd.data[i * c..(i + 1) * c];
                        let ms = row.iter().map(|v| v * v).sum::<f32>() / c as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        // dy_j = g_j * w_j ; dx = inv*dy - x * inv^3 / c * soma(dy*x)
                        let mut dot = 0.0;
                        for j in 0..c {
                            let dy = g.data[i * c + j] * wd.data[j];
                            dot += dy * row[j];
                            gw[j] += g.data[i * c + j] * row[j] * inv;
                        }
                        let coef = inv * inv * inv * dot / c as f32;
                        for j in 0..c {
                            let dy = g.data[i * c + j] * wd.data[j];
                            gx[i * c + j] = inv * dy - coef * row[j];
                        }
                    }
                    self.accum(x, Tensor::new(vec![r, c], gx));
                    self.accum(w, Tensor::new(vec![1, c], gw));
                }
                Op::L2NormalizeRows(a) => {
                    let xd = self.nodes[a].data.clone();
                    let y = self.nodes[idx].data.clone();
                    let (r, c) = (xd.rows(), xd.cols());
                    let mut ga = vec![0.0; r * c];
                    for i in 0..r {
                        let row = &xd.data[i * c..(i + 1) * c];
                        let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                        let dot: f32 = (0..c).map(|j| g.data[i * c + j] * y.data[i * c + j]).sum();
                        for j in 0..c {
                            ga[i * c + j] = (g.data[i * c + j] - y.data[i * c + j] * dot) / n;
                        }
                    }
                    self.accum(a, Tensor::new(vec![r, c], ga));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finite_diff_check(build: impl Fn(&mut Tape, Var) -> Var, x0: &[f32], shape: Vec<usize>) {
        // Gradiente analítico.
        let mut tape = Tape::new();
        let x = tape.leaf(Tensor::new(shape.clone(), x0.to_vec()));
        let loss = build(&mut tape, x);
        tape.backward(loss);
        let analytic = tape.grad(x).data.clone();
        // Diferenças finitas centrais.
        let eps = 1e-3f32;
        for i in 0..x0.len() {
            let mut vals = [0.0f32; 2];
            for (k, sign) in [1.0f32, -1.0].iter().enumerate() {
                let mut v = x0.to_vec();
                v[i] += sign * eps;
                let mut t = Tape::new();
                let xv = t.leaf(Tensor::new(shape.clone(), v));
                let l = build(&mut t, xv);
                vals[k] = t.data(l).item();
            }
            let numeric = (vals[0] - vals[1]) / (2.0 * eps);
            assert!(
                (analytic[i] - numeric).abs() < 5e-3,
                "índice {} analítico {} numérico {}",
                i, analytic[i], numeric
            );
        }
    }

    #[test]
    fn grad_matmul_silu() {
        finite_diff_check(
            |t, x| {
                let w = t.constant(Tensor::new(vec![3, 2], vec![0.5, -1.0, 2.0, 0.3, -0.7, 1.2]));
                let y = t.matmul(x, w);
                let y = t.silu(y);
                t.sum_all(y)
            },
            &[0.4, -0.9, 1.3, 0.2, 0.8, -0.5],
            vec![2, 3],
        );
    }

    #[test]
    fn grad_rms_norm_e_l2() {
        finite_diff_check(
            |t, x| {
                let w = t.constant(Tensor::new(vec![1, 4], vec![1.0, 0.5, 1.5, 0.8]));
                let y = t.rms_norm(x, w, 1e-5);
                let y = t.l2_normalize_rows(y);
                let c = t.constant(Tensor::new(vec![2, 4], vec![1., -2., 0.5, 3., -1., 0.7, 2., -0.4]));
                let y = t.mul(y, c);
                t.sum_all(y)
            },
            &[0.3, -1.1, 0.9, 2.0, -0.6, 0.4, 1.4, -0.2],
            vec![2, 4],
        );
    }

    #[test]
    fn grad_cross_entropy_e_gather() {
        finite_diff_check(
            |t, x| {
                let logits = t.gather_rows(x, &[0, 2, 1]);
                t.cross_entropy(logits, &[1, 0, 2])
            },
            &[0.2, 1.0, -0.5, 0.9, -1.3, 0.4, 0.6, 0.1, -0.8],
            vec![3, 3],
        );
    }

    #[test]
    fn grad_delta_state() {
        // Uma atualização da regra delta: S' = a*S*(I-b*k*kT)+b*v*kT, perda = soma(S'*q).
        finite_diff_check(
            |t, x| {
                let s = t.constant(Tensor::new(vec![2, 2], vec![0.5, -0.2, 0.1, 0.9]));
                let k = t.slice_cols(x, 0, 2);
                let k = t.l2_normalize_rows(k);
                let v = t.slice_cols(x, 2, 4);
                let kt = t.transpose(k);
                let kk = t.matmul(kt, k);
                let eye = t.constant(Tensor::new(vec![2, 2], vec![1., 0., 0., 1.]));
                let kk = t.scale(kk, 0.7);
                let neg = t.scale(kk, -1.0);
                let m = t.add(eye, neg);
                let s2 = t.matmul(s, m);
                let s2 = t.scale(s2, 0.95);
                let vt = t.transpose(v);
                let upd = t.matmul(vt, k);
                let upd = t.scale(upd, 0.7);
                let s3 = t.add(s2, upd);
                let q = t.constant(Tensor::new(vec![2, 1], vec![0.8, -0.6]));
                let o = t.matmul(s3, q);
                t.sum_all(o)
            },
            &[0.6, -0.8, 1.1, 0.3],
            vec![1, 4],
        );
    }
}
