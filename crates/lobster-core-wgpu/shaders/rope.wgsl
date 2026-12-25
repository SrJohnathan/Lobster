// RoPE no lugar sobre [batch, n_heads, head_dim].
// Cada invocação processa um par (cabeça, par de canais) de um token do lote.
// rope_type: 0 = Normal (pares consecutivos), 1 = Neox (pares separados).

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let position = params.p[0];
    let n_heads = params.p[1];
    let head_dim = params.p[2];
    let rope_dim = params.p[3];
    let freq_base = bitcast<f32>(params.p[4]);
    let rope_type = params.p[5];
    let batch = params.p[6];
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
    let pos = f32(position + token);
    let exponent = -2.0 * f32(pair) / f32(rope_dim);
    let angle = pos * pow(freq_base, exponent);
    let sin_angle = sin(angle);
    let cos_angle = cos(angle);
    var first_index = base + pair;
    var second_index = base + pair + half;
    if (rope_type == 0u) {
        first_index = base + pair * 2u;
        second_index = base + pair * 2u + 1u;
    }
    let first = data[first_index];
    let second = data[second_index];
    data[first_index] = first * cos_angle - second * sin_angle;
    data[second_index] = first * sin_angle + second * cos_angle;
}
