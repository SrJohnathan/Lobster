//! Tokenizador BPE byte-level simples, treinável até o vocabulário alvo.
//!
//! Começa nos 256 bytes e aprende merges por frequência de pares. É
//! O(n * merges) no treino: suficiente para o Maré-1 com corpus pequeno e
//! para o treino de fumaça; para corpus grande, otimizar depois.

use std::collections::HashMap;

/// Tokenizador BPE byte-level.
#[derive(Debug, Clone)]
pub struct Bpe {
    /// Merges na ordem aprendida: `(a, b) -> novo_id`.
    pub merges: Vec<(u32, u32)>,
    ranks: HashMap<(u32, u32), usize>,
}

impl Bpe {
    /// Só bytes, vocabulário 256.
    pub fn byte_level() -> Self {
        Self { merges: Vec::new(), ranks: HashMap::new() }
    }
    /// Tamanho do vocabulário.
    pub fn vocab_size(&self) -> usize { 256 + self.merges.len() }

    /// Treina merges até `vocab_alvo` sobre o corpus.
    pub fn train(corpus: &[u8], vocab_alvo: usize) -> Self {
        let mut ids: Vec<u32> = corpus.iter().map(|&b| b as u32).collect();
        let mut merges = Vec::new();
        while 256 + merges.len() < vocab_alvo {
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for w in ids.windows(2) {
                *counts.entry((w[0], w[1])).or_default() += 1;
            }
            let best = counts.iter().max_by_key(|&(_, &c)| c);
            let Some((&(a, b), &count)) = best else { break };
            if count < 2 { break; }
            let new_id = (256 + merges.len()) as u32;
            merges.push((a, b));
            let mut out = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    out.push(new_id);
                    i += 2;
                } else {
                    out.push(ids[i]);
                    i += 1;
                }
            }
            ids = out;
        }
        let ranks = merges.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        Self { merges, ranks }
    }

    /// Codifica texto em ids aplicando os merges por ordem de rank.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = text.bytes().map(|b| b as u32).collect();
        loop {
            let mut best: Option<(usize, usize)> = None; // (rank, posição)
            for i in 0..ids.len().saturating_sub(1) {
                if let Some(&rank) = self.ranks.get(&(ids[i], ids[i + 1])) {
                    if best.map_or(true, |(r, _)| rank < r) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((rank, _)) = best else { break };
            let (a, b) = self.merges[rank];
            let new_id = (256 + rank) as u32;
            let mut out = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    out.push(new_id);
                    i += 2;
                } else {
                    out.push(ids[i]);
                    i += 1;
                }
            }
            ids = out;
        }
        ids
    }

    /// Decodifica ids de volta para bytes e texto (com perda só em ids inválidos).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            self.expand(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
    fn expand(&self, id: u32, out: &mut Vec<u8>) {
        if id < 256 {
            out.push(id as u8);
        } else if let Some(&(a, b)) = self.merges.get((id - 256) as usize) {
            self.expand(a, out);
            self.expand(b, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bpe_aprende_e_reconstroi() {
        let corpus = "a maré sobe, a maré desce, a maré aprende. ".repeat(50);
        let tok = Bpe::train(corpus.as_bytes(), 320);
        assert!(tok.vocab_size() > 256);
        let ids = tok.encode("a maré aprende");
        assert!(ids.len() < "a maré aprende".len());
        assert_eq!(tok.decode(&ids), "a maré aprende");
    }
    #[test]
    fn byte_level_reconstroi() {
        let tok = Bpe::byte_level();
        let ids = tok.encode("olá, Maré!");
        assert_eq!(tok.decode(&ids), "olá, Maré!");
    }
}
