// GELU-mul com a aproximacao tanh do ggml:
// output[i] = 0.5 * gate[i] * (1 + tanh(0.7978846 * gate[i] * (1 + 0.044715 * gate[i]^2))) * up[i].
// p[0]=n. Bindings: 1=gate, 2=up, 3=output.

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
    if (index >= params.p[0]) {
        return;
    }
    let x = gate[index];
    let inner = 0.7978846 * x * (1.0 + 0.044715 * x * x);
    output[index] = 0.5 * x * (1.0 + tanh(inner)) * up[index];
}
