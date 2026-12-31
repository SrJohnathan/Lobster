//! Exportação e checkpoint em formato próprio documentado.
//!
//! GGUF de verdade fica para quando o Lobster for rodar a Maré; por hoje,
//! formato binário simples e versionado, suficiente para checkpoint e
//! retomada:
//!
//! ```text
//! magic "MARECK01"
//! u32 vocab, dim, layers, heads, expert_hidden, experts, top_k,
//!     page_size, page_top, page_summaries, variant (0=Mare,1=C0,2=C1,3=C2)
//! u32 n_params
//! por parâmetro: u32 nome_len, nome utf8, u32 ndim, ndim*u32 shape,
//!                u64 n, n*f32 dados (little-endian)
//! ```

use lobster_train_model::{Config, Model, Param, Variant};
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

fn variant_code(v: Variant) -> u32 {
    match v {
        Variant::Mare => 0,
        Variant::C0Gpt => 1,
        Variant::C1Delta => 2,
        Variant::C2DeltaAttention => 3,
    }
}
fn variant_from(code: u32) -> Variant {
    match code {
        1 => Variant::C0Gpt,
        2 => Variant::C1Delta,
        3 => Variant::C2DeltaAttention,
        _ => Variant::Mare,
    }
}

/// Salva checkpoint do modelo.
pub fn save_checkpoint(model: &Model, path: &Path) -> std::io::Result<()> {
    let cfg = &model.config;
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"MARECK01");
    for v in [cfg.vocab, cfg.dim, cfg.layers, cfg.heads, cfg.expert_hidden,
              cfg.experts, cfg.top_k, cfg.page_size, cfg.page_top, cfg.page_summaries] {
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    buf.extend_from_slice(&variant_code(cfg.variant).to_le_bytes());
    buf.extend_from_slice(&(model.params.len() as u32).to_le_bytes());
    for p in &model.params {
        buf.extend_from_slice(&(p.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(p.name.as_bytes());
        buf.extend_from_slice(&(p.shape.len() as u32).to_le_bytes());
        for &s in &p.shape {
            buf.extend_from_slice(&(s as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(p.data.len() as u64).to_le_bytes());
        for &x in &p.data {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    let mut f = fs::File::create(path)?;
    f.write_all(&buf)
}

/// Carrega checkpoint salvo por [`save_checkpoint`].
pub fn load_checkpoint(path: &Path) -> std::io::Result<Model> {
    let mut buf = Vec::new();
    fs::File::open(path)?.read_to_end(&mut buf)?;
    struct Reader<'a> { buf: &'a [u8], pos: usize }
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> std::io::Result<&'a [u8]> {
            if self.pos + n > self.buf.len() {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "checkpoint truncado"));
            }
            let s = &self.buf[self.pos..self.pos + n];
            self.pos += n;
            Ok(s)
        }
        fn u32v(&mut self) -> std::io::Result<u32> {
            Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
        }
    }
    let mut r = Reader { buf: &buf, pos: 0 };
    if r.take(8)? != b"MARECK01" {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "magic inválido"));
    }
    let config = Config {
        vocab: r.u32v()? as usize,
        dim: r.u32v()? as usize,
        layers: r.u32v()? as usize,
        heads: r.u32v()? as usize,
        expert_hidden: r.u32v()? as usize,
        experts: r.u32v()? as usize,
        top_k: r.u32v()? as usize,
        page_size: r.u32v()? as usize,
        page_top: r.u32v()? as usize,
        page_summaries: r.u32v()? as usize,
        variant: variant_from(r.u32v()?),
    };
    let n_params = r.u32v()? as usize;
    let mut params: Vec<Param> = Vec::new();
    for _ in 0..n_params {
        let name_len = r.u32v()? as usize;
        let name = String::from_utf8_lossy(r.take(name_len)?).into_owned();
        let ndim = r.u32v()? as usize;
        let mut shape = Vec::new();
        for _ in 0..ndim { shape.push(r.u32v()? as usize); }
        let n = u64::from_le_bytes(r.take(8)?.try_into().unwrap()) as usize;
        let raw = r.take(n * 4)?;
        let data = raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        params.push(Param { name, shape, data });
    }
    let mut model = Model::new(config, 0);
    assert_eq!(model.params.len(), params.len(), "checkpoint incompatível");
    for (dst, src) in model.params.iter_mut().zip(params.into_iter()) {
        assert_eq!(dst.name, src.name);
        assert_eq!(dst.shape, src.shape);
        dst.data = src.data;
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoint_ida_e_volta() {
        let m = Model::new(Config::tiny(Variant::Mare), 5);
        let path = std::env::temp_dir().join("mare-ckpt-test.bin");
        save_checkpoint(&m, &path).unwrap();
        let m2 = load_checkpoint(&path).unwrap();
        assert_eq!(m.param_count(), m2.param_count());
        assert_eq!(m.params[0].data, m2.params[0].data);
        let _ = fs::remove_file(path);
    }
}
