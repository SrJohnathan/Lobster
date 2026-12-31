// SiLU com escala: `output[i] = silu(input[i] * scalar)`.
// Usado no posto baixo das hyper-connections (`silu(lo / hc)`); a sigmoide
// usa o módulo numérico comum para bater bit a bit com `math::silu` do CPU.

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = params.p[0];
    let scalar = bitcast<f32>(params.p[1]);
    let i = wid.x * 64u + lid.x;
    if (i >= n) {
        return;
    }
    let x = input[i] * scalar;
    output[i] = x * lob_sigmoid(x);
}
