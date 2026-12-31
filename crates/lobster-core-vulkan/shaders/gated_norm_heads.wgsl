// RMSNorm por cabeça com gama `weight` e gate sigmoide de `z`:
// `out = (in * scale) * (weight[i] * sigmoid(z[i]))`, com
// `scale = (mean(in^2) + epsilon).sqrt().recip()` e `mean = sum / head_dim`.
// Um grupo de trabalho (64 threads) por cabeça.
//
// A soma dos quadrados espelha o kernel AVX2 do CPU: um acumulador de 8 raias
// (`acc[l]` soma as colunas `8k + l`) com FMA, soma horizontal na ordem do
// `hsum_ps`, divisão exata por `head_dim`, raiz/recíproco exatos e sigmoide
// determinística (`common_math`).

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> z: array<f32>;
@group(0) @binding(3) var<storage, read_write> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

var<workgroup> lanes: array<f32, 8>;
var<workgroup> scale_wg: f32;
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

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head_dim = params.p[0];
    let n_heads = params.p[1];
    let epsilon = bitcast<f32>(params.p[2]);
    let head = wid.x;
    if (head >= n_heads) {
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
                let v = input[base + i];
                sum = lob_bar(sum + lob_mul(v, v, zero), zero);
            }
            scale_wg = lob_inv_sqrt(lob_div(sum, f32(head_dim)) + epsilon, params.p[15]);
        }
        workgroupBarrier();
        let scale = scale_wg;
        var i = tid;
        loop {
            if (i >= head_dim) {
                break;
            }
            let gate = lob_recip(1.0 + lob_exp(-z[base + i]));
            // `lob_mul` materializa cada produto: sem a barreira o driver
            // reordena `(a * b) * (c * d)` e erra por 1 ULP contra o CPU.
            let zero = params.p[15];
            let scaled = lob_mul(input[base + i], scale, zero);
            let gated = lob_mul(weight[i], gate, zero);
            output[base + i] = lob_mul(scaled, gated, zero);
            i = i + 64u;
        }
        return;
    }
    if (tid < 8u) {
        var acc = 0.0;
        var index = tid;
        loop {
            if (index >= head_dim) {
                break;
            }
            let v = input[base + index];
            acc = lob_bar(fma(v, v, acc), params.p[15]);
            index = index + 8u;
        }
        lanes[tid] = acc;
    }
    workgroupBarrier();
    if (tid == 0u) {
        hsum_tmp[0] = lanes[0] + lanes[4];
        hsum_tmp[1] = lanes[1] + lanes[5];
        hsum_tmp[2] = lanes[2] + lanes[6];
        hsum_tmp[3] = lanes[3] + lanes[7];
    }
    workgroupBarrier();
    if (tid == 0u) {
        hsum_tmp[0] = hsum_tmp[0] + hsum_tmp[2];
        hsum_tmp[1] = hsum_tmp[1] + hsum_tmp[3];
    }
    workgroupBarrier();
    if (tid == 0u) {
        let mean = lob_div(hsum_tmp[0] + hsum_tmp[1], f32(head_dim));
        scale_wg = lob_inv_sqrt(mean + epsilon, params.p[15]);
    }
    workgroupBarrier();
    let scale = scale_wg;
    var i = tid;
    loop {
        if (i >= head_dim) {
            break;
        }
        let gate = lob_recip(1.0 + lob_exp(-z[base + i]));
        let zero = params.p[15];
        let scaled = lob_mul(input[base + i], scale, zero);
        let gated = lob_mul(weight[i], gate, zero);
        output[base + i] = lob_mul(scaled, gated, zero);
        i = i + 64u;
    }
}
