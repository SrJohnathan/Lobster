// Saída de atenção causal sobre scores já calculados.
// Cada invocação calcula out[token, head, dim] com softmax nas posições
// 0..start_position+token+1. Parâmetros em Params.p[0..8].

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> scores: array<f32>;
@group(0) @binding(2) var<storage, read_write> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params.p[0];
    let n_heads = params.p[1];
    let n_kv = params.p[2];
    let head_dim = params.p[3];
    let capacity = params.p[4];
    let start_position = params.p[5];
    let max_len = params.p[7];
    let token_head = gid.x;
    let dim = gid.y;
    let token = token_head / n_heads;
    if (token >= batch || dim >= head_dim) {
        return;
    }
    let head = token_head % n_heads;
    let group = n_heads / n_kv;
    let kv_head = head / group;
    let length = start_position + token + 1u;
    let score_base = token_head * max_len;
    var max_score = -3.402823466e38;
    for (var pos = 0u; pos < length; pos = pos + 1u) {
        max_score = max(max_score, scores[score_base + pos]);
    }
    var sum = 0.0;
    var acc = 0.0;
    let kv_base = kv_head * capacity * head_dim;
    for (var pos = 0u; pos < length; pos = pos + 1u) {
        let weight = exp(scores[score_base + pos] - max_score);
        sum = sum + weight;
        acc = acc + weight * values[kv_base + pos * head_dim + dim];
    }
    output[token_head * head_dim + dim] = acc / sum;
}
