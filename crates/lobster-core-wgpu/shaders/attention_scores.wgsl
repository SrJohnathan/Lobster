// Pontuações de atenção causal: scores[token, head, pos] = dot(q, k) * scale.
// Entradas: query [batch, n_heads, head_dim], keys [n_kv, capacity, head_dim].
// Grid: [batch * n_heads, start_position + batch]. Cada invocação calcula uma
// pontuação; posições além da janela causal do token não são escritas.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> query: array<f32>;
@group(0) @binding(2) var<storage, read_write> keys: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params.p[0];
    let n_heads = params.p[1];
    let n_kv = params.p[2];
    let head_dim = params.p[3];
    let capacity = params.p[4];
    let start_position = params.p[5];
    let scale = bitcast<f32>(params.p[6]);
    let max_len = params.p[7];
    let token_head = gid.x;
    let pos = gid.y;
    let token = token_head / n_heads;
    if (token >= batch) {
        return;
    }
    let length = start_position + token + 1u;
    if (pos >= length) {
        return;
    }
    let head = token_head % n_heads;
    let group = n_heads / n_kv;
    let kv_head = head / group;
    let q_base = token_head * head_dim;
    let k_base = (kv_head * capacity + pos) * head_dim;
    var dot = 0.0;
    for (var d = 0u; d < head_dim; d = d + 1u) {
        dot = dot + query[q_base + d] * keys[k_base + d];
    }
    scores[token_head * max_len + pos] = dot * scale;
}
