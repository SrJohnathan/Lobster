// RoPE no lugar sobre dois tensores com os mesmos parametros, exceto a
// quantidade de cabecas: primeiro os pares de `data_a`, depois os de
// `data_b`, num unico despacho. Um grupo de dois despachos `rope` vira um.
// p[0]=position, p[1]=n_heads_a, p[2]=n_heads_b, p[3]=head_dim,
// p[4]=rope_dim, p[5]=bits de freq_base, p[6]=rope_type (0=Normal, 1=Neox),
// p[7]=lote, p[8]=pares de A, p[9]=pares de B.
// Cada invocacao processa um par (token, cabeca, par de canais).

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> data_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> data_b: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let pairs_a = params.p[8];
    let half = params.p[4] / 2u;
    if (index < pairs_a) {
        let n_heads = params.p[1];
        let token_head = index / half;
        let token = token_head / n_heads;
        let position = params.p[0];
        let head_dim = params.p[3];
        let rope_dim = params.p[4];
        let freq_base = bitcast<f32>(params.p[5]);
        let rope_type = params.p[6];
        let pair = index % half;
        let head = token_head % n_heads;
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
        let first = data_a[first_index];
        let second = data_a[second_index];
        data_a[first_index] = first * cos_angle - second * sin_angle;
        data_a[second_index] = first * sin_angle + second * cos_angle;
        return;
    }
    let local = index - pairs_a;
    if (local >= params.p[9]) {
        return;
    }
    let n_heads = params.p[2];
    let token_head = local / half;
    let token = token_head / n_heads;
    let position = params.p[0];
    let head_dim = params.p[3];
    let rope_dim = params.p[4];
    let freq_base = bitcast<f32>(params.p[5]);
    let rope_type = params.p[6];
    let pair = local % half;
    let head = token_head % n_heads;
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
    let first = data_b[first_index];
    let second = data_b[second_index];
    data_b[first_index] = first * cos_angle - second * sin_angle;
    data_b[second_index] = first * sin_angle + second * cos_angle;
}
