//! Tabela de fatores IMRoPE para o kernel tabular neutro do plano.

use crate::error::ModelError;

/// Gera `[cos[0..half], sin[0..half]]` para uma rotação IMRoPE por seções.
///
/// O resultado pode ser aplicado a um subvetor de dimensão `rope_dim` por
/// `DevicePlan::rope_table`; dimensões da cabeça fora desse subvetor não mudam.
pub(super) fn table(
    rope_dim: usize,
    sections: [usize; 4],
    positions: [usize; 4],
    theta: f32,
) -> Result<Vec<f32>, ModelError> {
    if rope_dim == 0 || rope_dim % 2 != 0 || !theta.is_finite() || theta <= 0.0 {
        return Err(ModelError::InvalidConfig("parâmetros IMRoPE inválidos"));
    }
    let sect_dims = sections
        .iter()
        .try_fold(0usize, |sum, &section| sum.checked_add(section))
        .ok_or(ModelError::InvalidConfig("seções IMRoPE excedem usize"))?;
    let half = rope_dim / 2;
    let mut factors = vec![0.0f32; rope_dim];
    factors[..half].fill(1.0);
    if sect_dims == 0 {
        return Ok(factors);
    }

    let theta_scale = theta.powf(-2.0 / rope_dim as f32);
    let mut bases = positions.map(|position| position as f32);
    for i in 0..half {
        let sector = i % sect_dims;
        let axis = if sector % 3 == 1 && sector < 3 * sections[1] {
            1
        } else if sector % 3 == 2 && sector < 3 * sections[2] {
            2
        } else if sector % 3 == 0 && sector < 3 * sections[0] {
            0
        } else {
            3
        };
        let (sin, cos) = bases[axis].sin_cos();
        factors[i] = cos;
        factors[half + i] = sin;
        for base in &mut bases {
            *base *= theta_scale;
        }
    }
    Ok(factors)
}

#[cfg(test)]
mod tests {
    use super::table;
    use crate::qwen4::math::rope_imrope;

    #[test]
    fn table_matches_cpu_for_qwen_sections() {
        let rope_dim = 64;
        let sections = [11, 11, 10, 0];
        let positions = [7, 3, 5, 0];
        let factors = table(rope_dim, sections, positions, 1_000_000.0).expect("tabela");
        let mut expected = (0..rope_dim)
            .map(|index| (index as f32 * 0.03).sin())
            .collect::<Vec<_>>();
        let mut actual = expected.clone();
        rope_imrope(
            &mut expected,
            rope_dim,
            rope_dim,
            sections,
            positions,
            1_000_000.0,
        );
        let half = rope_dim / 2;
        for index in 0..half {
            let a = actual[index];
            let b = actual[index + half];
            let cos = factors[index];
            let sin = factors[index + half];
            actual[index] = a * cos - b * sin;
            actual[index + half] = a * sin + b * cos;
        }
        for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (got - want).abs() <= 1e-6,
                "IMRoPE[{index}]: {got} != {want}"
            );
        }
    }

    #[test]
    fn empty_sections_produce_identity_table() {
        let factors = table(8, [0; 4], [3; 4], 10_000.0).expect("identidade");
        assert_eq!(factors, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    }
}
