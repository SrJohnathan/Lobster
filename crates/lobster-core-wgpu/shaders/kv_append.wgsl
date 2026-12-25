// Acrescenta count posições de K/V ao cache residente.
// keys/values: [n_kv, capacity, head_dim]; k/v: [count, n_kv, head_dim].

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> keys: array<f32>;
@group(0) @binding(2) var<storage, read_write> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_kv = params.p[0];
    let capacity = params.p[1];
    let head_dim = params.p[2];
    let position = params.p[3];
    let count = params.p[4];
    let total = count * n_kv * head_dim;
    let index = gid.x;
    if (index >= total) {
        return;
    }
    let d = index % head_dim;
    let rest = index / head_dim;
    let head = rest % n_kv;
    let token = rest / n_kv;
    let src = (token * n_kv + head) * head_dim + d;
    let dst = (head * capacity + position + token) * head_dim + d;
    keys[dst] = k[src];
    values[dst] = v[src];
}
