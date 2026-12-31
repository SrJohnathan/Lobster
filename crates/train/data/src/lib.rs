//! Dados de treino: empacotamento de texto e tarefa sintética E0.

/// RNG determinístico simples (xorshift64*), sem dependências.
pub struct Rng(pub u64);
impl Rng {
    /// Nova semente.
    pub fn new(seed: u64) -> Self { Self(seed.max(1)) }
    /// Próximo u64.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    /// Inteiro em `[0, n)`.
    pub fn below(&mut self, n: usize) -> usize { (self.next_u64() % n as u64) as usize }
    /// Float em `[0, 1)`.
    pub fn f32(&mut self) -> f32 { (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32 }
}

/// Janelas de treino de comprimento fixo sobre um fluxo de tokens.
pub fn windows(tokens: &[u32], len: usize, stride: usize) -> Vec<Vec<u32>> {
    if tokens.len() < len { return Vec::new(); }
    let mut out = Vec::new();
    let mut i = 0;
    while i + len <= tokens.len() {
        out.push(tokens[i..i + len].to_vec());
        i += stride.max(1);
    }
    out
}

/// Exemplo da tarefa sintética E0: pares chave-valor, distratores e consulta.
#[derive(Debug, Clone)]
pub struct SyntheticExample {
    /// Sequência completa de tokens.
    pub ids: Vec<u32>,
    /// Posição da consulta (a chave repetida); a resposta é o próximo token.
    pub query_pos: usize,
    /// Valor esperado depois da consulta.
    pub answer: u32,
    /// Página (bloco de `page_size`) onde o par alvo foi escrito.
    pub answer_page: usize,
}

/// Layout de vocabulário sintético: chaves em `[16, 16+n_keys)`,
/// valores em `[1000, 1000+n_values)`, enchimento em `[2000, 2100)`.
/// Separador = 1, consulta = 2.
pub fn synthetic_example(
    rng: &mut Rng,
    n_pairs: usize,
    distance: usize,
    page_size: usize,
) -> SyntheticExample {
    let n_keys = 64usize;
    let n_values = 64usize;
    let mut ids: Vec<u32> = Vec::new();
    let mut pairs: Vec<(u32, u32, usize)> = Vec::new();
    for _ in 0..n_pairs {
        let key = 16 + rng.below(n_keys) as u32;
        let val = 1000 + rng.below(n_values) as u32;
        pairs.push((key, val, ids.len()));
        ids.push(key);
        ids.push(val);
        ids.push(1);
    }
    let target = pairs[rng.below(pairs.len())];
    // Enchimento até a distância pedida a partir do par alvo.
    while ids.len() < target.2 + distance {
        ids.push(2000 + rng.below(100) as u32);
    }
    ids.push(2);
    let query_pos = ids.len();
    ids.push(target.0);
    ids.push(target.1);
    SyntheticExample {
        answer_page: target.2 / page_size.max(1),
        ids,
        query_pos,
        answer: target.1,
    }
}

/// Corpus de fumaça embutido: português + código repetidos com variação.
/// Serve para provar que a perda cai, não para treinar de verdade.
pub fn smoke_corpus() -> String {
    let base = "A maré sobe e desce, e o modelo aprende o que guardar. \
        O estado recorrente resume o passado sem guardar cada token. \
        As páginas guardam os ids e recalculam o detalhe quando ele é pedido. \
        fn treinar(modelo, dados) { for passo in dados { let perda = modelo.passo(passo); } } \
        Bytes lidos por token decidem a velocidade, não só os flops. \
        O controle GPT guarda tudo; a Maré aprende o que lembrar. ";
    let mut s = String::new();
    for i in 0..40 {
        s.push_str(base);
        s.push_str(&format!("Rodada {} do treino de fumaça. ", i));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sintetica_tem_resposta_e_pagina() {
        let mut rng = Rng::new(42);
        let ex = synthetic_example(&mut rng, 8, 256, 64);
        assert_eq!(ex.ids[ex.query_pos + 1], ex.answer);
        assert!(ex.ids.len() > 256);
        assert_eq!(ex.answer_page, ex.ids.iter().position(|&t| t == ex.ids[ex.query_pos]).unwrap() / 64);
    }
    #[test]
    fn janelas() {
        let w = windows(&[1, 2, 3, 4, 5], 3, 1);
        assert_eq!(w.len(), 3);
        assert_eq!(w[2], vec![3, 4, 5]);
    }
}
