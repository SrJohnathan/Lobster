// Copia linhas de uma tabela de embedding densa: output[t, i] = table[tokens[t], i].

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> table: array<f32>;
@group(0) @binding(2) var<storage, read_write> tokens: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = params.p[0];
    let count = params.p[1];
    let column = gid.x;
    let token_index = gid.y;
    if (column >= dim || token_index >= count) {
        return;
    }
    let token = tokens[token_index];
    output[token_index * dim + column] = table[token * dim + column];
}
