// Gate sigmoide elemento a elemento: `output[i] = input[i] * sigmoid(gate[i])`.
// Usa a sigmoide determinística (`lob_recip(1 + lob_exp(-x))`), espelhando
// `qwen4::math::sigmoid`. `input` e `output` podem ser o mesmo tensor.
// p[0]=n; slots: 0=input, 1=gate, 2=output.

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.p[0];
    let index = gid.x;
    if (index >= n) {
        return;
    }
    let sig = lob_recip(1.0 + lob_exp(-gate[index]));
    output[index] = input[index] * sig;
}
