// Atenção causal em um passe com softmax online por blocos.
// Um grupo de trabalho (64 threads) por (token, cabeça). As posições são
// processadas em blocos de até 1024: as pontuações do bloco ficam em memória
// compartilhada, o máximo e a soma são reduzidos no grupo e o vetor de saída
// é acumulado pelas threads (cada thread cuida das dimensões d = tid + i*64,
// até 8, isto é, head_dim <= 512). São ~6 barreiras por bloco, em vez de duas
// por posição.
//
// Parâmetros: p[0]=batch, p[1]=n_heads, p[2]=n_kv, p[3]=head_dim,
// p[4]=capacity, p[5]=start_position, p[6]=scale (bits f32),
// p[7]=max_len (reservado), p[8]=window (0 = sem janela).
// Layouts: query [batch, n_heads, head_dim], keys/values
// [n_kv, capacity, head_dim], output [batch, n_heads, head_dim].
// Precondições validadas no host: n_heads % n_kv == 0, head_dim <= 512,
// start_position + batch <= capacity.

const CHUNK: u32 = 1024u;

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> query: array<f32>;
@group(0) @binding(2) var<storage, read_write> keys: array<f32>;
@group(0) @binding(3) var<storage, read_write> values: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

var<workgroup> scores: array<f32, 1024>;
var<workgroup> reduce_buf: array<f32, 64>;
var<workgroup> shared_m: f32;
var<workgroup> shared_l: f32;
var<workgroup> shared_alpha: f32;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let token_head = wid.x;
    let batch = params.p[0];
    let n_heads = params.p[1];
    let n_kv = params.p[2];
    let head_dim = params.p[3];
    let capacity = params.p[4];
    let start_position = params.p[5];
    let scale = bitcast<f32>(params.p[6]);
    let window = params.p[8];
    let token = token_head / n_heads;
    if (token >= batch) {
        return;
    }
    let head = token_head % n_heads;
    let group = n_heads / n_kv;
    let kv_head = head / group;
    let length = start_position + token + 1u;
    var first = 0u;
    if (window > 0u && length > window) {
        first = length - window;
    }
    let tid = lid.x;
    let q_base = token_head * head_dim;
    let kv_head_base = kv_head * capacity * head_dim;

    var acc: array<f32, 8>;
    for (var i = 0u; i < 8u; i = i + 1u) {
        acc[i] = 0.0;
    }
    if (tid == 0u) {
        shared_m = -1.0e38;
        shared_l = 0.0;
    }
    workgroupBarrier();

    var chunk_start = first;
    loop {
        if (chunk_start >= length) {
            break;
        }
        let chunk_len = min(CHUNK, length - chunk_start);
        // Pontuações do bloco: cada thread calcula posições tid, tid+64, ...
        var local_max = -1.0e38;
        var pos_local = tid;
        loop {
            if (pos_local >= chunk_len) {
                break;
            }
            let kv_base = kv_head_base + (chunk_start + pos_local) * head_dim;
            var dot = 0.0;
            for (var d = 0u; d < head_dim; d = d + 1u) {
                dot = dot + query[q_base + d] * keys[kv_base + d];
            }
            let score = dot * scale;
            scores[pos_local] = score;
            local_max = max(local_max, score);
            pos_local = pos_local + 64u;
        }
        reduce_buf[tid] = local_max;
        workgroupBarrier();
        if (tid == 0u) {
            var chunk_max = -1.0e38;
            for (var j = 0u; j < 64u; j = j + 1u) {
                chunk_max = max(chunk_max, reduce_buf[j]);
            }
            let m_new = max(shared_m, chunk_max);
            shared_alpha = exp(shared_m - m_new);
            shared_m = m_new;
        }
        workgroupBarrier();
        let m_new = shared_m;
        let alpha = shared_alpha;
        // Pesos do bloco e soma local.
        var local_sum = 0.0;
        pos_local = tid;
        loop {
            if (pos_local >= chunk_len) {
                break;
            }
            let weight = exp(scores[pos_local] - m_new);
            scores[pos_local] = weight;
            local_sum = local_sum + weight;
            pos_local = pos_local + 64u;
        }
        reduce_buf[tid] = local_sum;
        workgroupBarrier();
        if (tid == 0u) {
            var chunk_sum = 0.0;
            for (var j = 0u; j < 64u; j = j + 1u) {
                chunk_sum = chunk_sum + reduce_buf[j];
            }
            shared_l = shared_l * alpha + chunk_sum;
        }
        workgroupBarrier();
        // Saída: cada thread acumula as dimensões que lhe pertencem.
        for (var i = 0u; i < 8u; i = i + 1u) {
            let d = tid + i * 64u;
            if (d < head_dim) {
                var sum = acc[i] * alpha;
                var pos = 0u;
                loop {
                    if (pos >= chunk_len) {
                        break;
                    }
                    let v_index = kv_head_base + (chunk_start + pos) * head_dim + d;
                    sum = sum + scores[pos] * values[v_index];
                    pos = pos + 1u;
                }
                acc[i] = sum;
            }
        }
        workgroupBarrier();
        chunk_start = chunk_start + chunk_len;
    }

    if (tid == 0u) {
        shared_l = 1.0 / shared_l;
    }
    workgroupBarrier();
    let inv_l = shared_l;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let d = tid + i * 64u;
        if (d < head_dim) {
            output[q_base + d] = acc[i] * inv_l;
        }
    }
}
