// RMSNorm por cabeça com gama compartilhada entre cabeças:
// `out[h, i] = (in[h, i] * scale) * weight[i]`, com
// `scale = (sum(in[h, i]^2) / head_dim + epsilon)^(-1/2)`.
// A soma dos quadrados é linear e sequencial na ordem das dimensões, com
// multiplicação separada da soma (`lob_mul`), espelhando
// `qwen4::math::rms_norm_heads_in_place`/`rms_norm_into` do CPU (também usada
// para a chave agrupada do indexador, com `heads = 1`).
// Um grupo de trabalho (64 threads) por cabeça: a thread 0 fecha a soma e as
// demais aplicam a escala e a gama; `input` e `output` podem ser o mesmo
// tensor (a escrita acontece depois da barreira). A soma carrega oito valores
// por passo antes de encadear as multiplicações na ordem crescente das
// dimensões, escondendo a latência das cargas globais sem alterar o
// arredondamento.

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> input: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> scale_wg: f32;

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
    let zero = params.p[15];
    if (tid == 0u) {
        var sum = 0.0;
        var i = 0u;
        loop {
            if (i + 7u >= head_dim) {
                break;
            }
            let v0 = input[base + i];
            let v1 = input[base + i + 1u];
            let v2 = input[base + i + 2u];
            let v3 = input[base + i + 3u];
            let v4 = input[base + i + 4u];
            let v5 = input[base + i + 5u];
            let v6 = input[base + i + 6u];
            let v7 = input[base + i + 7u];
            sum = lob_bar(sum + lob_mul(v0, v0, zero), zero);
            sum = lob_bar(sum + lob_mul(v1, v1, zero), zero);
            sum = lob_bar(sum + lob_mul(v2, v2, zero), zero);
            sum = lob_bar(sum + lob_mul(v3, v3, zero), zero);
            sum = lob_bar(sum + lob_mul(v4, v4, zero), zero);
            sum = lob_bar(sum + lob_mul(v5, v5, zero), zero);
            sum = lob_bar(sum + lob_mul(v6, v6, zero), zero);
            sum = lob_bar(sum + lob_mul(v7, v7, zero), zero);
            i = i + 8u;
        }
        loop {
            if (i >= head_dim) {
                break;
            }
            let v = input[base + i];
            sum = lob_bar(sum + lob_mul(v, v, zero), zero);
            i = i + 1u;
        }
        let mean = lob_div(sum, f32(head_dim));
        scale_wg = lob_inv_sqrt(mean + epsilon, zero);
    }
    workgroupBarrier();
    let scale = scale_wg;
    var i = tid;
    loop {
        if (i + 192u >= head_dim) {
            break;
        }
        let x0 = input[base + i];
        let x1 = input[base + i + 64u];
        let x2 = input[base + i + 128u];
        let x3 = input[base + i + 192u];
        let w0 = weight[i];
        let w1 = weight[i + 64u];
        let w2 = weight[i + 128u];
        let w3 = weight[i + 192u];
        output[base + i] = lob_mul(lob_mul(x0, scale, zero), w0, zero);
        output[base + i + 64u] = lob_mul(lob_mul(x1, scale, zero), w1, zero);
        output[base + i + 128u] = lob_mul(lob_mul(x2, scale, zero), w2, zero);
        output[base + i + 192u] = lob_mul(lob_mul(x3, scale, zero), w3, zero);
        i = i + 256u;
    }
    loop {
        if (i >= head_dim) {
            break;
        }
        output[base + i] = lob_mul(lob_mul(input[base + i], scale, zero), weight[i], zero);
        i = i + 64u;
    }
}
