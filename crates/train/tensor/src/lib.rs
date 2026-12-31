//! Tensor denso f32 com operações de referência.
//!
//! Fundação numérica do treino da Maré: correção e simplicidade antes de
//! desempenho. Sem GPU, sem SIMD, sem dependências.

/// Tensor denso f32 em ordem row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    /// Forma, ex.: `[linhas, colunas]`.
    pub shape: Vec<usize>,
    /// Dados row-major.
    pub data: Vec<f32>,
}

impl Tensor {
    /// Cria validando o tamanho.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        let n: usize = shape.iter().product();
        assert_eq!(n, data.len(), "shape {:?} pede {} elementos", shape, n);
        Self { shape, data }
    }
    /// Tensor de zeros.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Self { shape, data: vec![0.0; n] }
    }
    /// Tensor preenchido com um valor.
    pub fn full(shape: Vec<usize>, v: f32) -> Self {
        let n: usize = shape.iter().product();
        Self { shape, data: vec![v; n] }
    }
    /// Escalar como tensor `[1, 1]`.
    pub fn scalar(v: f32) -> Self { Self::new(vec![1, 1], vec![v]) }
    /// Número de elementos.
    pub fn numel(&self) -> usize { self.data.len() }
    /// Linhas.
    pub fn rows(&self) -> usize { self.shape[0] }
    /// Colunas.
    pub fn cols(&self) -> usize { *self.shape.get(1).unwrap_or(&1) }
    /// Valor de tensor de um elemento.
    pub fn item(&self) -> f32 { assert_eq!(self.numel(), 1); self.data[0] }
    /// Nova forma, mesmos dados.
    pub fn reshape(&self, shape: Vec<usize>) -> Self { Self::new(shape, self.data.clone()) }
    /// Transposta 2D.
    pub fn transpose(&self) -> Self {
        let (r, c) = (self.rows(), self.cols());
        let mut out = vec![0.0; r * c];
        for i in 0..r { for j in 0..c { out[j * r + i] = self.data[i * c + j]; } }
        Self::new(vec![c, r], out)
    }
    /// Produto matricial 2D, ordem i-k-j.
    pub fn matmul(&self, other: &Tensor) -> Self {
        let (m, k) = (self.rows(), self.cols());
        let (k2, n) = (other.rows(), other.cols());
        assert_eq!(k, k2, "matmul {:?} x {:?}", self.shape, other.shape);
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for kk in 0..k {
                let a = self.data[i * k + kk];
                if a != 0.0 {
                    let brow = &other.data[kk * n..(kk + 1) * n];
                    let orow = &mut out[i * n..(i + 1) * n];
                    for j in 0..n { orow[j] += a * brow[j]; }
                }
            }
        }
        Self::new(vec![m, n], out)
    }
    fn broadcast_shape(&self, other: &Tensor) -> (usize, usize) {
        let r = self.rows().max(other.rows());
        let c = self.cols().max(other.cols());
        assert!((self.rows() == r || self.rows() == 1) && (other.rows() == r || other.rows() == 1)
            && (self.cols() == c || self.cols() == 1) && (other.cols() == c || other.cols() == 1),
            "broadcast {:?} com {:?}", self.shape, other.shape);
        (r, c)
    }
    fn at_broadcast(&self, i: usize, j: usize) -> f32 {
        let ii = if self.rows() == 1 { 0 } else { i };
        let jj = if self.cols() == 1 { 0 } else { j };
        self.data[ii * self.cols() + jj]
    }
    fn binary(&self, other: &Tensor, f: impl Fn(f32, f32) -> f32) -> Self {
        let (r, c) = self.broadcast_shape(other);
        let mut out = vec![0.0; r * c];
        for i in 0..r { for j in 0..c {
            out[i * c + j] = f(self.at_broadcast(i, j), other.at_broadcast(i, j));
        } }
        Self::new(vec![r, c], out)
    }
    /// Soma com broadcast 2D.
    pub fn add(&self, other: &Tensor) -> Self { self.binary(other, |a, b| a + b) }
    /// Multiplicação elemento a elemento com broadcast.
    pub fn mul(&self, other: &Tensor) -> Self { self.binary(other, |a, b| a * b) }
    /// Divisão elemento a elemento com broadcast.
    pub fn div(&self, other: &Tensor) -> Self { self.binary(other, |a, b| a / b) }
    /// Multiplica por escalar.
    pub fn scale(&self, s: f32) -> Self {
        Self::new(self.shape.clone(), self.data.iter().map(|x| x * s).collect())
    }
    /// Função elemento a elemento.
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Self {
        Self::new(self.shape.clone(), self.data.iter().map(|x| f(*x)).collect())
    }
    /// Soma total.
    pub fn sum(&self) -> f32 { self.data.iter().sum() }
    /// Fatia de linhas `[start, end)`.
    pub fn slice_rows(&self, start: usize, end: usize) -> Self {
        let c = self.cols();
        Self::new(vec![end - start, c], self.data[start * c..end * c].to_vec())
    }
    /// Fatia de colunas `[start, end)`.
    pub fn slice_cols(&self, start: usize, end: usize) -> Self {
        let (r, c) = (self.rows(), self.cols());
        let mut out = Vec::with_capacity(r * (end - start));
        for i in 0..r { out.extend_from_slice(&self.data[i * c + start..i * c + end]); }
        Self::new(vec![r, end - start], out)
    }
    /// Concatena linhas.
    pub fn concat_rows(parts: &[Tensor]) -> Self {
        let c = parts[0].cols();
        let r: usize = parts.iter().map(|p| p.rows()).sum();
        let mut out = Vec::with_capacity(r * c);
        for p in parts { assert_eq!(p.cols(), c); out.extend_from_slice(&p.data); }
        Self::new(vec![r, c], out)
    }
    /// Concatena colunas.
    pub fn concat_cols(parts: &[Tensor]) -> Self {
        let r = parts[0].rows();
        let c: usize = parts.iter().map(|p| p.cols()).sum();
        let mut out = vec![0.0; r * c];
        let mut off = 0;
        for p in parts {
            assert_eq!(p.rows(), r);
            for i in 0..r {
                out[i * c + off..i * c + off + p.cols()]
                    .copy_from_slice(&p.data[i * p.cols()..(i + 1) * p.cols()]);
            }
            off += p.cols();
        }
        Self::new(vec![r, c], out)
    }
    /// Coleta linhas por índice.
    pub fn gather_rows(&self, indices: &[usize]) -> Self {
        let c = self.cols();
        let mut out = Vec::with_capacity(indices.len() * c);
        for &i in indices { out.extend_from_slice(&self.data[i * c..(i + 1) * c]); }
        Self::new(vec![indices.len(), c], out)
    }
    /// Softmax por linha estável.
    pub fn softmax_rows(&self) -> Self {
        let (r, c) = (self.rows(), self.cols());
        let mut out = vec![0.0; r * c];
        for i in 0..r {
            let row = &self.data[i * c..(i + 1) * c];
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0;
            for j in 0..c { let e = (row[j] - m).exp(); out[i * c + j] = e; s += e; }
            for j in 0..c { out[i * c + j] /= s; }
        }
        Self::new(vec![r, c], out)
    }
    /// Reduz gradiente broadcast à forma original.
    pub fn reduce_broadcast(&self, shape: &[usize]) -> Self {
        let (r, c) = (shape[0], *shape.get(1).unwrap_or(&1));
        let mut out = vec![0.0; r * c];
        for i in 0..self.rows() { for j in 0..self.cols() {
            let ii = if r == 1 { 0 } else { i };
            let jj = if c == 1 { 0 } else { j };
            out[ii * c + jj] += self.data[i * self.cols() + j];
        } }
        Self::new(shape.to_vec(), out)
    }
}

/// Sigmoid.
pub fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
/// SiLU.
pub fn silu(x: f32) -> f32 { x * sigmoid(x) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matmul_e_broadcast() {
        let a = Tensor::new(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]);
        let b = Tensor::new(vec![3, 2], vec![7., 8., 9., 10., 11., 12.]);
        assert_eq!(a.matmul(&b).data, vec![58., 64., 139., 154.]);
        let c = a.add(&Tensor::new(vec![1, 3], vec![10., 20., 30.]));
        assert_eq!(c.data, vec![11., 22., 33., 14., 25., 36.]);
        assert_eq!(c.reduce_broadcast(&[1, 3]).data, vec![25., 47., 69.]);
    }
    #[test]
    fn softmax_soma_um() {
        let s = Tensor::new(vec![2, 3], vec![1., 2., 3., 100., 100., 100.]).softmax_rows();
        assert!((s.data[0..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((s.data[3] - 1.0 / 3.0).abs() < 1e-6);
    }
}
