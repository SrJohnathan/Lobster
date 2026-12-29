// RoPE no lugar com tabela de cos/sin fornecida pelo chamador.
// Pares girados: (i, i + head_dim/2) dentro de cada cabeca (convencao Neox).
// p[0]=lote, p[1]=n_heads, p[2]=head_dim.
// data: [lote, n_heads, head_dim]; table: [lote, head_dim], com cos[0..half]
// seguido de sin[0..half] em cada linha (half = head_dim/2).

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;
@group(0) @binding(2) var<storage, read> table: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params.p[0];
    let n_heads = params.p[1];
    let head_dim = params.p[2];
    let half = head_dim / 2u;
    let total = batch * n_heads * half;
    let index = gid.x;
    if (index >= total) {
        return;
    }
    let pair = index % half;
    let token_head = index / half;
    let head = token_head % n_heads;
    let token = token_head / n_heads;
    let base = (token * n_heads + head) * head_dim;
    let table_base = token * head_dim;
    let cos_v = table[table_base + pair];
    let sin_v = table[table_base + half + pair];
    let first = data[base + pair];
    let second = data[base + pair + half];
    data[base + pair] = first * cos_v - second * sin_v;
    data[base + pair + half] = first * sin_v + second * cos_v;
}
