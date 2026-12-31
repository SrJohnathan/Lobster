// RoPE no lugar com tabela de cos/sin sobre as primeiras `rope_dim`
// dimensões de cada cabeça, com pares (i, i + rope_dim/2) — a convenção do
// IMRoPE por seções e do RoPE Neox do Qwen4 (dimensões >= rope_dim ficam
// intactas).
// p[0]=lote, p[1]=n_heads, p[2]=head_dim, p[3]=rope_dim.
// data: [lote, n_heads, head_dim]; table: [lote, rope_dim], com
// cos[0..half] seguido de sin[0..half] em cada linha (half = rope_dim/2).
// As quatro multiplicações passam por `lob_mul` para o driver não contrair
// `a*cos - b*sin` em FMA (o CPU arredonda cada produto antes de somar).

// include: common_math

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
    let rope_dim = params.p[3];
    let half = rope_dim / 2u;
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
    let table_base = token * rope_dim;
    let cos_v = table[table_base + pair];
    let sin_v = table[table_base + half + pair];
    let first = data[base + pair];
    let second = data[base + pair + half];
    let zero = params.p[15];
    let a_cos = lob_mul(first, cos_v, zero);
    let b_sin = lob_mul(second, sin_v, zero);
    let a_sin = lob_mul(first, sin_v, zero);
    let b_cos = lob_mul(second, cos_v, zero);
    data[base + pair] = a_cos - b_sin;
    data[base + pair + half] = a_sin + b_cos;
}
