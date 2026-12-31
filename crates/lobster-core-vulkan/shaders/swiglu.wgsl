// SwiGLU: output[i] = silu(gate[i]) * up[i], com silu(x) = x / (1 + exp(-x)).
// Usa o módulo numérico comum (`lob_exp`, o polinômio Cephes do `exp_ps`
// AVX2, e `lob_div`, divisão corretamente arredondada) para bater bit a bit
// com o `swiglu_f32` AVX2 do CPU em comprimentos múltiplos de 8; `lob_mul`
// impede o driver de fundir o produto final em FMA.
// p[0]=n; slots: 0=gate, 1=up, 2=saída.

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read_write> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let n = params.p[0];
    if (index >= n) {
        return;
    }
    let zero = params.p[15];
    let value = gate[index];
    let e = lob_exp(-value);
    let silu = lob_div(value, 1.0 + e);
    output[index] = lob_mul(silu, up[index], zero);
}
