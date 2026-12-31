// RMSNorm por grupo com gama própria por grupo (hyper-connections).
// `input`/`output` têm forma `[grupos, n]`; `weight` tem `grupos * n` gamas no
// layout por grupo (o grupo `row` usa `weight[row * n .. (row + 1) * n]`).
//
// A ordem de arredondamento espelha o kernel AVX2 do CPU:
// - dois acumuladores de 8 raias: `acc0[l]` soma as colunas `16k + l` e
//   `acc1[l]` as colunas `16k + 8 + l`, com FMA por elemento;
// - a soma total é `hsum_ps(acc0 + acc1)`;
// - a escala é `(soma / n + eps).sqrt().recip()` com divisão/raiz exatas;
// - a saída é `(valor * escala) * gama` (duas multiplicações).
// Um grupo de trabalho (64 threads) por grupo; as threads 0..15 acumulam as
// 16 raias (uma passada sequencial por raia) e as demais aplicam a escala.

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> lanes: array<f32, 16>;
var<workgroup> scale_wg: f32;
// Parciais do hsum separadas por barreiras: sem elas o driver reassocia a
// árvore de somas e a escala diverge do CPU por 1 ULP em alguns grupos.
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
    let row = wid.x;
    let n = params.p[0];
    let rows = params.p[1];
    let epsilon = bitcast<f32>(params.p[2]);
    if (row >= rows) {
        return;
    }
    let tid = lid.x;
    let base = row * n;
    if (n % 8u != 0u) {
        // Tamanho fora do múltiplo de 8: soma linear sequencial, como o
        // caminho escalar do CPU (multiplicação separada da soma).
        let zero = params.p[15];
        if (tid == 0u) {
            var sum = 0.0;
            for (var i = 0u; i < n; i = i + 1u) {
                let v = input[base + i];
                sum = lob_bar(sum + lob_mul(v, v, zero), zero);
            }
            scale_wg = lob_inv_sqrt(lob_div(sum, f32(n)) + epsilon, params.p[15]);
        }
        workgroupBarrier();
        let scale = scale_wg;
        var i = tid;
        loop {
            if (i >= n) {
                break;
            }
            output[base + i] = lob_mul(
                lob_mul(input[base + i], scale, params.p[15]), weight[base + i], params.p[15]);
            i = i + 64u;
        }
        return;
    }
    if (tid < 16u) {
        let lane = tid & 7u;
        let half = tid >> 3u;
        let zero = params.p[15];
        var acc = 0.0;
        var index = half * 8u + lane;
        // Oito passos por iteração: as cargas saem adiantadas (a latência da
        // memória global não fica no caminho crítico) e a cadeia de FMA
        // continua na ordem crescente das colunas, como no CPU.
        loop {
            if (index + 112u >= n) {
                break;
            }
            let v0 = input[base + index];
            let v1 = input[base + index + 16u];
            let v2 = input[base + index + 32u];
            let v3 = input[base + index + 48u];
            let v4 = input[base + index + 64u];
            let v5 = input[base + index + 80u];
            let v6 = input[base + index + 96u];
            let v7 = input[base + index + 112u];
            acc = lob_bar(fma(v0, v0, acc), zero);
            acc = lob_bar(fma(v1, v1, acc), zero);
            acc = lob_bar(fma(v2, v2, acc), zero);
            acc = lob_bar(fma(v3, v3, acc), zero);
            acc = lob_bar(fma(v4, v4, acc), zero);
            acc = lob_bar(fma(v5, v5, acc), zero);
            acc = lob_bar(fma(v6, v6, acc), zero);
            acc = lob_bar(fma(v7, v7, acc), zero);
            index = index + 128u;
        }
        loop {
            if (index >= n) {
                break;
            }
            let v = input[base + index];
            acc = lob_bar(fma(v, v, acc), zero);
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
        scale_wg = lob_inv_sqrt(lob_div(hsum_tmp[0] + hsum_tmp[1], f32(n)) + epsilon, params.p[15]);
    }
    workgroupBarrier();
    let scale = scale_wg;
    let zero = params.p[15];
    var i = tid;
    loop {
        if (i + 192u >= n) {
            break;
        }
        let x0 = input[base + i];
        let x1 = input[base + i + 64u];
        let x2 = input[base + i + 128u];
        let x3 = input[base + i + 192u];
        let w0 = weight[base + i];
        let w1 = weight[base + i + 64u];
        let w2 = weight[base + i + 128u];
        let w3 = weight[base + i + 192u];
        output[base + i] = lob_mul(lob_mul(x0, scale, zero), w0, zero);
        output[base + i + 64u] = lob_mul(lob_mul(x1, scale, zero), w1, zero);
        output[base + i + 128u] = lob_mul(lob_mul(x2, scale, zero), w2, zero);
        output[base + i + 192u] = lob_mul(lob_mul(x3, scale, zero), w3, zero);
        i = i + 256u;
    }
    loop {
        if (i >= n) {
            break;
        }
        output[base + i] = lob_mul(lob_mul(input[base + i], scale, zero), weight[base + i], zero);
        i = i + 64u;
    }
}
