// Soma um viés a cada linha, no lugar: data[i] += bias[i % bias_len].

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;
@group(0) @binding(2) var<storage, read_write> bias: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let total = params.p[0];
    let bias_len = params.p[1];
    if (index >= total) {
        return;
    }
    data[index] = data[index] + bias[index % bias_len];
}
