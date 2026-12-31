// L2 norm por cabeça no lugar: `x = x * (sum(x^2) + epsilon).sqrt().recip()`.
// Um grupo de trabalho (64 threads) por cabeça.
//
// A soma dos quadrados espelha o kernel AVX2 do CPU: dois acumuladores de 8
// raias (colunas `16k + l` e `16k + 8 + l`) com FMA, soma horizontal na ordem
// do `hsum_ps`, e escala `(soma + eps).sqrt().recip()` exata.

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;

var<workgroup> lanes: array<f32, 16>;
var<workgroup> scale_wg: f32;
// Parciais do hsum separadas por barreiras (ver `rms_norm_grouped.wgsl`).
var<workgroup> hsum_tmp: array<f32, 8>;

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

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head_dim = params.p[0];
    let heads = params.p[1];
    let epsilon = bitcast<f32>(params.p[2]);
    let head = wid.x;
    if (head >= heads) {
        return;
    }
    let tid = lid.x;
    let base = head * head_dim;
    if (head_dim % 8u != 0u) {
        // Tamanho fora do múltiplo de 8: soma linear sequencial, como o
        // caminho escalar do CPU (multiplicação separada da soma).
        let zero = params.p[15];
        if (tid == 0u) {
            var sum = 0.0;
            for (var i = 0u; i < head_dim; i = i + 1u) {
                let v = data[base + i];
                sum = lob_bar(sum + lob_mul(v, v, zero), zero);
            }
            scale_wg = lob_inv_sqrt(sum + epsilon, params.p[15]);
        }
        workgroupBarrier();
        let scale = scale_wg;
        var i = tid;
        loop {
            if (i >= head_dim) {
                break;
            }
            data[base + i] = data[base + i] * scale;
            i = i + 64u;
        }
        return;
    }
    if (tid < 16u) {
        let lane = tid & 7u;
        let half = tid >> 3u;
        var acc = 0.0;
        var index = half * 8u + lane;
        loop {
            if (index >= head_dim) {
                break;
            }
            let v = data[base + index];
            acc = lob_bar(fma(v, v, acc), params.p[15]);
            index = index + 16u;
        }
        lanes[tid] = acc;
    }
    workgroupBarrier();
    if (tid == 0u) {
        hsum_tmp[0] = lanes[0] + lanes[8];
        hsum_tmp[1] = lanes[1] + lanes[9];
        hsum_tmp[2] = lanes[2] + lanes[10];
        hsum_tmp[3] = lanes[3] + lanes[11];
        hsum_tmp[4] = lanes[4] + lanes[12];
        hsum_tmp[5] = lanes[5] + lanes[13];
        hsum_tmp[6] = lanes[6] + lanes[14];
        hsum_tmp[7] = lanes[7] + lanes[15];
    }
    workgroupBarrier();
    if (tid == 0u) {
        hsum_tmp[0] = hsum_tmp[0] + hsum_tmp[4];
        hsum_tmp[1] = hsum_tmp[1] + hsum_tmp[5];
        hsum_tmp[2] = hsum_tmp[2] + hsum_tmp[6];
        hsum_tmp[3] = hsum_tmp[3] + hsum_tmp[7];
    }
    workgroupBarrier();
    if (tid == 0u) {
        hsum_tmp[0] = hsum_tmp[0] + hsum_tmp[2];
        hsum_tmp[1] = hsum_tmp[1] + hsum_tmp[3];
    }
    workgroupBarrier();
    if (tid == 0u) {
        hsum_tmp[0] = hsum_tmp[0] + hsum_tmp[1];
    }
    workgroupBarrier();
    if (tid == 0u) {
        scale_wg = lob_inv_sqrt(hsum_tmp[0] + epsilon, params.p[15]);
    }
    workgroupBarrier();
    let scale = scale_wg;
    var i = tid;
    loop {
        if (i >= head_dim) {
            break;
        }
        data[base + i] = data[base + i] * scale;
        i = i + 64u;
    }
}
