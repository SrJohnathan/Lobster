// Passo da recorrência delta net com estado persistente no dispositivo.
//
// `state` tem `n_v_heads * head_dim * head_dim` valores, transposto por
// cabeça: `M[j * head_dim + i] = S[i][j]`, como `steps::delta_recurrence`.
// `q`/`k` têm `n_k_heads * head_dim` (a cabeça `h` usa `h % n_k_heads`);
// `v`/`out` têm `n_v_heads * head_dim`; `gate`/`beta` têm `n_v_heads`.
// `p[3]` traz `scale = 1 / sqrt(head_dim)` em bits f32, calculado no CPU.
//
// Um grupo de trabalho (8 threads) cuida de uma linha `j` de uma cabeça. Cada
// thread acumula uma raia (`i = lane, lane + 8, ...`) com FMA, como o kernel
// AVX2 do CPU; a soma horizontal segue a ordem do `hsum_ps`; `decay` usa o
// expoente determinístico; `decay * projection` é arredondado separadamente
// (`lob_mul`) antes da subtração, como no CPU.

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@group(0) @binding(5) var<storage, read_write> gate: array<f32>;
@group(0) @binding(6) var<storage, read_write> beta: array<f32>;
@group(0) @binding(7) var<storage, read_write> output: array<f32>;

var<workgroup> lanes: array<f32, 8>;
var<workgroup> delta_wg: f32;
// Parciais do hsum separadas por barreiras (ver `rms_norm_grouped.wgsl`).
var<workgroup> hsum_tmp: array<f32, 4>;

// Soma horizontal das oito raias, na ordem do `hsum_ps` do AVX2.
fn lob_hsum8(
    l0: f32, l1: f32, l2: f32, l3: f32,
    l4: f32, l5: f32, l6: f32, l7: f32,
) -> f32 {
    let h0 = l0 + l4;
    let h1 = l1 + l5;
    let h2 = l2 + l6;
    let h3 = l3 + l7;
    return (h0 + h2) + (h1 + h3);
}

@compute @workgroup_size(8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_v_heads = params.p[0];
    let n_k_heads = params.p[1];
    let head_dim = params.p[2];
    let scale = bitcast<f32>(params.p[3]);
    let zero = params.p[15];
    let j = wid.x;
    let head = wid.y;
    if (j >= head_dim || head >= n_v_heads) {
        return;
    }
    let lane = lid.x;
    let source = (head % n_k_heads) * head_dim;
    let matrix = head_dim * head_dim;
    let base = head * matrix + j * head_dim;
    let decay = lob_exp(gate[head]);
    let beta_h = beta[head];
    if (head_dim % 8u != 0u) {
        // Tamanho fora do múltiplo de 8: referência escalar sequencial
        // (decai a linha, projeta, atualiza e lê) com multiplicações separadas.
        if (lane == 0u) {
            var projection = 0.0;
            for (var i = 0u; i < head_dim; i = i + 1u) {
                let value = state[base + i] * decay;
                state[base + i] = value;
                projection = lob_bar(projection + lob_mul(value, k[source + i], zero), zero);
            }
            let delta = (v[head * head_dim + j] - projection) * beta_h;
            var read = 0.0;
            for (var i = 0u; i < head_dim; i = i + 1u) {
                let updated = state[base + i] + lob_mul(delta, k[source + i], zero);
                state[base + i] = updated;
                read = lob_bar(read + lob_mul(updated, q[source + i], zero), zero);
            }
            output[head * head_dim + j] = read * scale;
        }
        return;
    }
    // Primeira passagem: projeção da linha sobre `k` (uma raia por thread).
    var acc = 0.0;
    var index = lane;
    loop {
        if (index >= head_dim) {
            break;
        }
        acc = lob_bar(fma(state[base + index], k[source + index], acc), zero);
        index = index + 8u;
    }
    lanes[lane] = acc;
    workgroupBarrier();
    if (lane == 0u) {
        hsum_tmp[0] = lanes[0] + lanes[4];
        hsum_tmp[1] = lanes[1] + lanes[5];
        hsum_tmp[2] = lanes[2] + lanes[6];
        hsum_tmp[3] = lanes[3] + lanes[7];
    }
    workgroupBarrier();
    if (lane == 0u) {
        hsum_tmp[0] = hsum_tmp[0] + hsum_tmp[2];
        hsum_tmp[1] = hsum_tmp[1] + hsum_tmp[3];
    }
    workgroupBarrier();
    if (lane == 0u) {
        let projection = hsum_tmp[0] + hsum_tmp[1];
        let scaled = lob_mul(decay, projection, zero);
        delta_wg = (v[head * head_dim + j] - scaled) * beta_h;
    }
    workgroupBarrier();
    let delta = delta_wg;
    // Segunda passagem: atualiza a linha e projeta sobre `q`.
    var read = 0.0;
    index = lane;
    loop {
        if (index >= head_dim) {
            break;
        }
        let dk = lob_mul(delta, k[source + index], zero);
        let updated = lob_bar(fma(state[base + index], decay, dk), zero);
        state[base + index] = updated;
        read = lob_bar(fma(updated, q[source + index], read), zero);
        index = index + 8u;
    }
    lanes[lane] = read;
    workgroupBarrier();
    if (lane == 0u) {
        hsum_tmp[0] = lanes[0] + lanes[4];
        hsum_tmp[1] = lanes[1] + lanes[5];
        hsum_tmp[2] = lanes[2] + lanes[6];
        hsum_tmp[3] = lanes[3] + lanes[7];
    }
    workgroupBarrier();
    if (lane == 0u) {
        hsum_tmp[0] = hsum_tmp[0] + hsum_tmp[2];
        hsum_tmp[1] = hsum_tmp[1] + hsum_tmp[3];
    }
    workgroupBarrier();
    if (lane == 0u) {
        hsum_tmp[0] = hsum_tmp[0] + hsum_tmp[1];
    }
    workgroupBarrier();
    if (lane == 0u) {
        output[head * head_dim + j] = hsum_tmp[0] * scale;
    }
}
