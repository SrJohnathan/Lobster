use lobster_core_quant::q8_0;
use lobster_core_tensor::DType;

/// Reconstrói a ativação quantizada quando o caminho inteiro Q8_0 está ativo.
///
/// Em `x86_64` com AVX2/FMA o kernel inteiro é o padrão; `LOBSTER_Q8_0_INTEGER=0`
/// força o caminho F32, que usa a entrada original.
pub fn reference_input(dtype: DType, values: &[f32]) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    let integer = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && std::env::var_os("LOBSTER_Q8_0_INTEGER").as_deref() != Some(std::ffi::OsStr::new("0"));
    #[cfg(not(target_arch = "x86_64"))]
    let integer = false;
    if dtype != DType::Q8_0 || !integer {
        return values.to_vec();
    }
    let mut encoded = vec![0; values.len() / 32 * 34];
    let mut decoded = vec![0.0; values.len()];
    q8_0::quantize_row(values, &mut encoded).expect("entrada em blocos completos");
    q8_0::dequantize_row(&encoded, &mut decoded).expect("blocos Q8_0");
    decoded
}
