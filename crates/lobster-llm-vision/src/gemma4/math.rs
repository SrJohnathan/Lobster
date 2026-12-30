//! Operações de referência e paralelas do ViT Gemma 4.
//!
//! O caminho sem pool (`pool == None`) é a referência escalar single-thread,
//! usada nos testes de paridade; com pool, cada operação distribui linhas
//! contíguas entre as threads configuradas e reaproveita os buffers do
//! chamador, sem clonar tensores.

use lobster_core_cpu::ThreadPool;

use crate::VisionError;

use super::{Config, parallel::for_each_rows, rope::RopeTable};

// RMSNorm independente para cada linha.
pub(super) fn rms(row: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    let scale = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + eps)
        .sqrt()
        .recip();
    for (i, v) in row.iter_mut().enumerate() {
        *v *= scale * weight.map_or(1.0, |w| w[i]);
    }
}

/// Normaliza cada linha de `input` em `out`, sem clonar nem alocar.
///
/// `weight` define a largura das linhas; `input` e `out` precisam ter o mesmo
/// tamanho, múltiplo de `weight.len()`.
pub(super) fn normalize_into(
    input: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
    pool: Option<&ThreadPool>,
) -> Result<(), VisionError> {
    let width = weight.len();
    if width == 0 || input.len() != out.len() || input.len() % width != 0 {
        return Err(VisionError::Invalid(
            "forma de ativação incompatível com a norma".into(),
        ));
    }
    let rows = input.len() / width;
    let inv_width = 1.0 / width as f32;
    for_each_rows(pool, rows, width, out, |range, dst| {
        for (local, row) in dst.chunks_exact_mut(width).enumerate() {
            let base = (range.start + local) * width;
            let src = &input[base..base + width];
            let scale = (src.iter().map(|v| v * v).sum::<f32>() * inv_width + eps)
                .sqrt()
                .recip();
            for i in 0..width {
                row[i] = src[i] * (scale * weight[i]);
            }
        }
    });
    Ok(())
}

/// Aplica RMSNorm sem pesos e dessa vez no lugar, linha a linha.
pub(super) fn rms_in_place(
    values: &mut [f32],
    width: usize,
    eps: f32,
    pool: Option<&ThreadPool>,
) -> Result<(), VisionError> {
    if width == 0 || values.len() % width != 0 {
        return Err(VisionError::Invalid(
            "forma de ativação incompatível com a norma".into(),
        ));
    }
    let rows = values.len() / width;
    let inv_width = 1.0 / width as f32;
    for_each_rows(pool, rows, width, values, |_, rows_slice| {
        for row in rows_slice.chunks_exact_mut(width) {
            let scale = (row.iter().map(|v| v * v).sum::<f32>() * inv_width + eps)
                .sqrt()
                .recip();
            for v in row.iter_mut() {
                *v *= scale;
            }
        }
    });
    Ok(())
}

/// Q/K recebem RMSNorm por cabeça e RoPE bidimensional; V recebe RMSNorm sem peso.
pub(super) fn prepare_qkv(
    values: &mut [f32],
    weight: Option<&[f32]>,
    cfg: &Config,
    rope: &RopeTable,
    pool: Option<&ThreadPool>,
) -> Result<(), VisionError> {
    let width = cfg.width;
    if width == 0 || cfg.heads == 0 || width % cfg.heads != 0 || values.len() % width != 0 {
        return Err(VisionError::Invalid("QKV com forma inválida".into()));
    }
    let rows = values.len() / width;
    let dim = width / cfg.heads;
    let rotate = weight.is_some();
    for_each_rows(pool, rows, width, values, |range, slice| {
        for (local, row) in slice.chunks_exact_mut(width).enumerate() {
            let token = range.start + local;
            for head in row.chunks_exact_mut(dim) {
                rms(head, weight, cfg.eps);
                if rotate {
                    rope.apply_head(head, token);
                }
            }
        }
    });
    Ok(())
}

/// Soma `b` em `a` no lugar, linha a linha de largura `width`.
pub(super) fn add_in_place(
    a: &mut [f32],
    b: &[f32],
    width: usize,
    pool: Option<&ThreadPool>,
) -> Result<(), VisionError> {
    if width == 0 || a.len() != b.len() || a.len() % width != 0 {
        return Err(VisionError::Invalid(
            "residual com formas incompatíveis".into(),
        ));
    }
    let rows = a.len() / width;
    for_each_rows(pool, rows, width, a, |range, dst| {
        for (local, row) in dst.chunks_exact_mut(width).enumerate() {
            let base = (range.start + local) * width;
            for (value, other) in row.iter_mut().zip(&b[base..base + width]) {
                *value += other;
            }
        }
    });
    Ok(())
}

/// GELU aproximada multiplicada pela projeção up, no lugar de `gate`.
pub(super) fn gated_gelu_in_place(
    gate: &mut [f32],
    up: &[f32],
    width: usize,
    pool: Option<&ThreadPool>,
) -> Result<(), VisionError> {
    if width == 0 || gate.len() != up.len() || gate.len() % width != 0 {
        return Err(VisionError::Invalid("GELU com formas incompatíveis".into()));
    }
    let rows = gate.len() / width;
    for_each_rows(pool, rows, width, gate, |range, dst| {
        for (local, row) in dst.chunks_exact_mut(width).enumerate() {
            let base = (range.start + local) * width;
            for (value, &y) in row.iter_mut().zip(&up[base..base + width]) {
                let x = *value;
                *value = 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh()) * y;
            }
        }
    });
    Ok(())
}

/// Média espacial de blocos merge × merge, seguida de escala sqrt(width).
pub(super) fn pool(
    input: &[f32],
    gx: usize,
    gy: usize,
    cfg: &Config,
    out: &mut [f32],
    pool: Option<&ThreadPool>,
) -> Result<(), VisionError> {
    if gx % cfg.merge != 0 || gy % cfg.merge != 0 {
        return Err(VisionError::Invalid(
            "grade visual não alinhada ao pooling".into(),
        ));
    }
    let merged_x = gx / cfg.merge;
    let merged_y = gy / cfg.merge;
    let rows = merged_x * merged_y;
    if input.len() != gx * gy * cfg.width || out.len() != rows * cfg.width {
        return Err(VisionError::Invalid(
            "pooling com formas incompatíveis".into(),
        ));
    }
    let scale = (cfg.width as f32).sqrt() / (cfg.merge * cfg.merge) as f32;
    for_each_rows(pool, rows, cfg.width, out, |range, dst| {
        for (local, row) in dst.chunks_exact_mut(cfg.width).enumerate() {
            let index = range.start + local;
            let (x_out, y_out) = (index % merged_x, index / merged_x);
            row.fill(0.0);
            for dy in 0..cfg.merge {
                for dx in 0..cfg.merge {
                    let src = ((y_out * cfg.merge + dy) * gx + x_out * cfg.merge + dx) * cfg.width;
                    for (value, &source) in row.iter_mut().zip(&input[src..src + cfg.width]) {
                        *value += source * scale;
                    }
                }
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemma4::rope::RopeTable;

    // Configuração pequena para exercitar todas as operações do host.
    fn config() -> Config {
        Config {
            patch: 2,
            width: 8,
            heads: 2,
            ffn: 16,
            blocks: 1,
            merge: 2,
            eps: 1e-6,
            mean: [0.0; 3],
            std: [1.0; 3],
            output: 4,
        }
    }

    // Valores pseudoaleatórios determinísticos em [-1, 1).
    fn values(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
                unit * 2.0 - 1.0
            })
            .collect()
    }

    // O caminho paralelo precisa repetir o escalar em todas as operações.
    #[test]
    fn operacoes_paralelas_batem_com_referencia() {
        let cfg = config();
        let workers = ThreadPool::new(4).expect("pool");
        let rows = 6;
        let data = values(101, rows * cfg.width);
        let weight = values(102, cfg.width);
        let eps = cfg.eps;

        let mut single = vec![0.0_f32; data.len()];
        normalize_into(&data, &weight, eps, &mut single, None).expect("norm");
        let mut parallel = vec![0.0_f32; data.len()];
        normalize_into(&data, &weight, eps, &mut parallel, Some(&workers)).expect("norm p");
        assert_eq!(single, parallel);

        let other: Vec<f32> = data.iter().map(|v| 0.5 - v).collect();
        let mut a_single = data.clone();
        add_in_place(&mut a_single, &other, cfg.width, None).expect("add");
        let mut a_parallel = data.clone();
        add_in_place(&mut a_parallel, &other, cfg.width, Some(&workers)).expect("add p");
        assert_eq!(a_single, a_parallel);

        let up = values(103, rows * cfg.ffn);
        let mut gate_single = values(104, rows * cfg.ffn);
        let mut gate_parallel = gate_single.clone();
        gated_gelu_in_place(&mut gate_single, &up, cfg.ffn, None).expect("gelu");
        gated_gelu_in_place(&mut gate_parallel, &up, cfg.ffn, Some(&workers)).expect("gelu p");
        assert_eq!(gate_single, gate_parallel);

        let rope = RopeTable::new(&cfg, 4, 2);
        let mut q_single = values(105, rows * cfg.width);
        let mut q_parallel = q_single.clone();
        prepare_qkv(&mut q_single, Some(&weight), &cfg, &rope, None).expect("qkv");
        prepare_qkv(&mut q_parallel, Some(&weight), &cfg, &rope, Some(&workers)).expect("qkv p");
        assert_eq!(q_single, q_parallel);

        let input = values(106, 4 * 2 * cfg.width);
        let mut p_single = vec![0.0_f32; 2 * cfg.width];
        pool(&input, 4, 2, &cfg, &mut p_single, None).expect("pool");
        let mut p_parallel = vec![0.0_f32; 2 * cfg.width];
        pool(&input, 4, 2, &cfg, &mut p_parallel, Some(&workers)).expect("pool p");
        assert_eq!(p_single, p_parallel);

        let mut rms_single = data.clone();
        let mut rms_parallel = rms_single.clone();
        rms_in_place(&mut rms_single, cfg.width, eps, None).expect("rms");
        rms_in_place(&mut rms_parallel, cfg.width, eps, Some(&workers)).expect("rms p");
        assert_eq!(rms_single, rms_parallel);
    }

    // Caso pequeno calculado à mão: normalização e GELU.
    #[test]
    fn normalizacao_e_gelu_simples() {
        let mut out = vec![0.0_f32; 2];
        normalize_into(&[3.0, 4.0], &[1.0, 2.0], 0.0, &mut out, None).expect("norm");
        let scale = (0.5_f32 * (9.0 + 16.0)).sqrt().recip();
        assert!((out[0] - 3.0 * (scale * 1.0)).abs() < 1e-6);
        assert!((out[1] - 4.0 * (scale * 2.0)).abs() < 1e-6);

        let mut gate = vec![0.0_f32, 1.0];
        gated_gelu_in_place(&mut gate, &[2.0, 3.0], 2, None).expect("gelu");
        assert_eq!(gate[0], 0.0);
        let x = 1.0_f32;
        let expected = 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh()) * 3.0;
        assert!((gate[1] - expected).abs() < 1e-6);
    }
}
