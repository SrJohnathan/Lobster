//! Operações de referência específicas do Gemma 4.

use lobster_core_backend::Backend;
use lobster_core_tensor::Tensor;

use crate::ModelError;

use super::profile;

// Produto linear reutilizando os tensores do workspace (sem alocar por chamada).
pub(super) fn linear_into(
    workspace: &mut super::model::LinearWorkspace,
    backend: &dyn Backend,
    weight: &Tensor,
    input: &[f32],
    out: &mut Vec<f32>,
) -> Result<(), ModelError> {
    profile::linear(|| {
        let dims = weight.shape().dims();
        if dims.len() != 2 || dims[1] != input.len() {
            return Err(ModelError::InvalidConfig(
                "produto linear Gemma 4 incompatível",
            ));
        }
        let (input_tensor, output_tensor) = workspace.pair(input.len(), dims[0])?;
        input_tensor
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("entrada linear deve ser F32"))?
            .copy_from_slice(input);
        backend.mat_vec(weight, input_tensor, output_tensor)?;
        let data = output_tensor
            .as_f32()
            .ok_or(ModelError::InvalidConfig("saída linear deve ser F32"))?;
        out.clear();
        out.extend_from_slice(data);
        Ok(())
    })
}

/// Copia a saída F32 de um tensor para o buffer reutilizável do chamador.
fn copy_output(tensor: &Tensor, out: &mut Vec<f32>) -> Result<(), ModelError> {
    let data = tensor
        .as_f32()
        .ok_or(ModelError::InvalidConfig("saída linear deve ser F32"))?;
    out.clear();
    out.extend_from_slice(data);
    Ok(())
}

/// Valida as dimensões de uma projeção informada como `(peso, saída)`.
fn check_dims(weight: &Tensor, input_len: usize) -> Result<[usize; 2], ModelError> {
    let dims = weight.shape().dims();
    if dims.len() != 2 || dims[1] != input_len {
        return Err(ModelError::InvalidConfig(
            "produto linear Gemma 4 incompatível",
        ));
    }
    Ok([dims[0], dims[1]])
}

/// Executa duas projeções com a mesma entrada em um único despacho do backend.
///
/// Entradas relevantes: dois pesos `[linhas, colunas]` compatíveis com
/// `input`; os buffers de saída são redimensionados por cópia. Erros:
/// dimensões incompatíveis ou saída não F32.
pub(super) fn linear2_into(
    workspace: &mut super::model::LinearWorkspace,
    backend: &dyn Backend,
    weight_a: &Tensor,
    weight_b: &Tensor,
    input: &[f32],
    out_a: &mut Vec<f32>,
    out_b: &mut Vec<f32>,
) -> Result<(), ModelError> {
    profile::linear(|| {
        let [rows_a, cols] = check_dims(weight_a, input.len())?;
        let [rows_b, cols_b] = check_dims(weight_b, input.len())?;
        if cols_b != cols {
            return Err(ModelError::InvalidConfig(
                "produto linear Gemma 4 incompatível",
            ));
        }
        let (input_t, output_a, output_b) = workspace.pair2(cols, rows_a, rows_b)?;
        input_t
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("entrada linear deve ser F32"))?
            .copy_from_slice(input);
        backend.mat_vec_group(input_t, &mut [(weight_a, output_a), (weight_b, output_b)])?;
        copy_output(output_a, out_a)?;
        copy_output(output_b, out_b)
    })
}

/// Executa três projeções com a mesma entrada em um único despacho do backend.
///
/// Entradas relevantes: três pesos `[linhas, colunas]` compatíveis com
/// `input`; os buffers de saída são redimensionados por cópia. Erros:
/// dimensões incompatíveis ou saída não F32.
#[allow(clippy::too_many_arguments)]
pub(super) fn linear3_into(
    workspace: &mut super::model::LinearWorkspace,
    backend: &dyn Backend,
    weight_a: &Tensor,
    weight_b: &Tensor,
    weight_c: &Tensor,
    input: &[f32],
    out_a: &mut Vec<f32>,
    out_b: &mut Vec<f32>,
    out_c: &mut Vec<f32>,
) -> Result<(), ModelError> {
    profile::linear(|| {
        let [rows_a, cols] = check_dims(weight_a, input.len())?;
        let [rows_b, cols_b] = check_dims(weight_b, input.len())?;
        let [rows_c, cols_c] = check_dims(weight_c, input.len())?;
        if cols_b != cols || cols_c != cols {
            return Err(ModelError::InvalidConfig(
                "produto linear Gemma 4 incompatível",
            ));
        }
        let (input_t, output_a, output_b, output_c) =
            workspace.pair3(cols, rows_a, rows_b, rows_c)?;
        input_t
            .as_f32_mut()
            .ok_or(ModelError::InvalidConfig("entrada linear deve ser F32"))?
            .copy_from_slice(input);
        backend.mat_vec_group(
            input_t,
            &mut [
                (weight_a, output_a),
                (weight_b, output_b),
                (weight_c, output_c),
            ],
        )?;
        copy_output(output_a, out_a)?;
        copy_output(output_b, out_b)?;
        copy_output(output_c, out_c)
    })
}

/// Aplica o softcap de logits `cap * tanh(v / cap)` em todo o slice.
///
/// `cap` precisa ser positivo e finito. Usa AVX2/FMA quando disponível e a
/// mesma fórmula escalar como referência.
pub(super) fn softcap(values: &mut [f32], cap: f32) {
    #[cfg(target_arch = "x86_64")]
    if super::simd::available() {
        // SAFETY: AVX2/FMA detectados e `cap > 0` garantido pelo modelo.
        unsafe { super::simd::softcap(values, cap) };
        return;
    }
    for v in values {
        *v = cap * (*v / cap).tanh();
    }
}

// RMSNorm é aplicado separadamente a cada cabeça ou segmento PLE.
pub(super) fn rms(input: &mut [f32], weight: Option<&[f32]>, epsilon: f32) {
    profile::rms(|| {
        #[cfg(target_arch = "x86_64")]
        if super::simd::available() {
            // SAFETY: AVX2/FMA detectados e o peso, quando presente, tem o
            // mesmo comprimento da entrada (contrato dos chamadores).
            unsafe { super::simd::rms(input, weight, epsilon) };
            return;
        }
        let mean = input.iter().map(|v| v * v).sum::<f32>() / input.len() as f32;
        let scale = (mean + epsilon).sqrt().recip();
        for (i, value) in input.iter_mut().enumerate() {
            *value *= scale * weight.map_or(1.0, |w| w[i]);
        }
    });
}

/// Frequências do RoPE: `theta^(-2i/dim) / fator` para cada par `i`.
///
/// Calculadas uma vez na carga do modelo; o forward só avalia `posição × freq`.
pub(super) fn rope_frequencies(theta: f32, dim: usize, factors: Option<&[f32]>) -> Vec<f32> {
    (0..dim / 2)
        .map(|i| {
            let factor = factors.map_or(1.0, |f| f[i]);
            theta.powf(-2.0 * i as f32 / dim as f32) / factor
        })
        .collect()
}

/// Seno e cosseno do RoPE para uma posição, reutilizáveis entre cabeças e
/// camadas que compartilham a mesma tabela de frequências.
pub(super) fn rope_sin_cos(position: usize, frequencies: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut sin = Vec::with_capacity(frequencies.len());
    let mut cos = Vec::with_capacity(frequencies.len());
    rope_sin_cos_into(position, frequencies, &mut sin, &mut cos);
    (sin, cos)
}

/// Preenche `sin` e `cos` com o RoPE da posição, reutilizando buffers.
pub(super) fn rope_sin_cos_into(
    position: usize,
    frequencies: &[f32],
    sin: &mut Vec<f32>,
    cos: &mut Vec<f32>,
) {
    sin.clear();
    cos.clear();
    for &frequency in frequencies {
        let angle = position as f32 * frequency;
        let (s, c) = angle.sin_cos();
        sin.push(s);
        cos.push(c);
    }
}

/// Aplica o RoPE (pares `(i, i + dim/2)`) com seno e cosseno pré-computados.
pub(super) fn rope(values: &mut [f32], dim: usize, sin: &[f32], cos: &[f32]) {
    profile::rope(|| {
        #[cfg(target_arch = "x86_64")]
        if super::simd::available() {
            // SAFETY: AVX2/FMA detectados; `dim` é par e `sin`/`cos` têm dim/2.
            unsafe { super::simd::rope(values, dim, sin, cos) };
            return;
        }
        rope_scalar(values, dim, sin, cos);
    });
}

// Referência escalar do RoPE usada quando não há AVX2.
fn rope_scalar(values: &mut [f32], dim: usize, sin: &[f32], cos: &[f32]) {
    let half = dim / 2;
    for head in values.chunks_exact_mut(dim) {
        for i in 0..half {
            let a = head[i];
            let b = head[i + half];
            head[i] = a * cos[i] - b * sin[i];
            head[i + half] = a * sin[i] + b * cos[i];
        }
    }
}

// Aproximação tanh de GELU usada por ggml.
pub(super) fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
}

/// `out[i] = gelu(gate[i]) * up[i]`, vetorizado em AVX2 quando disponível.
pub(super) fn gelu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if super::simd::available() {
        // SAFETY: AVX2/FMA detectados e os três slices têm o mesmo tamanho.
        unsafe { super::simd::gelu_mul(gate, up, out) };
        return;
    }
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = gelu(gate[index]) * up[index];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_preserves_norm_and_uses_factors() {
        let mut a = [1.0, 2.0, 3.0, 4.0];
        let mut b = a;
        let (sin_a, cos_a) = rope_sin_cos(2, &rope_frequencies(10_000.0, 4, None));
        let (sin_b, cos_b) = rope_sin_cos(2, &rope_frequencies(10_000.0, 4, Some(&[2.0, 2.0])));
        rope(&mut a, 4, &sin_a, &cos_a);
        rope(&mut b, 4, &sin_b, &cos_b);
        assert_ne!(a, b);
        assert!((a.iter().map(|x| x * x).sum::<f32>() - 30.0).abs() < 1e-4);
    }
}
