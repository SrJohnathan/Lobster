// SwiGLU: output[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i].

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
    let value = gate[index];
    let silu = value / (1.0 + exp(-value));
    output[index] = silu * up[index];
}
