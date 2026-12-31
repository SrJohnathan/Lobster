// Produto matriz-vetor de peso denso F32 com a mesma ordem de soma do
// `dense_simd::dot_f32` AVX2 do CPU: oito acumuladores em FMA (passo 8) e a
// redução fixa `((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7))`. Usado pelo roteador do
// MoE para que os logits (e a escolha dos especialistas) sejam bit a bit iguais
// aos do caminho CPU.
//
// Cada grupo de trabalho processa quatro linhas com 32 threads (oito por
// linha, uma por acumulador): a thread faz a sua cadeia sequencial de FMA com
// oito passos desenrolados (as cargas ficam em voo antes das FMA) e a thread
// 0 de cada linha reduz na ordem exata. `lob_bar`/`lob_mul` (XOR com o zero de
// runtime `params.p[15]`) impedem o driver de reassociar somas ou fundir a
// multiplicação da cauda em FMA.
// p[0]=linhas, p[1]=colunas; slots: 0=peso, 1=entrada, 2=saída.

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> parcial: array<f32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = params.p[0];
    let cols = params.p[1];
    let zero = params.p[15];
    let local_row = lid.x / 8u;
    let lane = lid.x % 8u;
    let row = wid.x * 4u + local_row;
    var acc = 0.0;
    if (row < rows) {
        let base = row * cols;
        let count = (cols / 8u) * 8u;
        var i = 0u;
        loop {
            if (i + 64u > count) {
                break;
            }
            let w0 = weight[base + i + lane];
            let x0 = input[i + lane];
            let w1 = weight[base + i + 8u + lane];
            let x1 = input[i + 8u + lane];
            let w2 = weight[base + i + 16u + lane];
            let x2 = input[i + 16u + lane];
            let w3 = weight[base + i + 24u + lane];
            let x3 = input[i + 24u + lane];
            let w4 = weight[base + i + 32u + lane];
            let x4 = input[i + 32u + lane];
            let w5 = weight[base + i + 40u + lane];
            let x5 = input[i + 40u + lane];
            let w6 = weight[base + i + 48u + lane];
            let x6 = input[i + 48u + lane];
            let w7 = weight[base + i + 56u + lane];
            let x7 = input[i + 56u + lane];
            acc = fma(w0, x0, acc);
            acc = fma(w1, x1, acc);
            acc = fma(w2, x2, acc);
            acc = fma(w3, x3, acc);
            acc = fma(w4, x4, acc);
            acc = fma(w5, x5, acc);
            acc = fma(w6, x6, acc);
            acc = fma(w7, x7, acc);
            i = i + 64u;
        }
        loop {
            if (i >= count) {
                break;
            }
            acc = fma(weight[base + i + lane], input[i + lane], acc);
            i = i + 8u;
        }
    }
    parcial[lid.x] = acc;
    workgroupBarrier();
    if (lane == 0u && row < rows) {
        let p = local_row * 8u;
        let s0 = lob_bar(parcial[p + 0u] + parcial[p + 4u], zero);
        let s1 = lob_bar(parcial[p + 2u] + parcial[p + 6u], zero);
        let s2 = lob_bar(s0 + s1, zero);
        let t0 = lob_bar(parcial[p + 1u] + parcial[p + 5u], zero);
        let t1 = lob_bar(parcial[p + 3u] + parcial[p + 7u], zero);
        let t2 = lob_bar(t0 + t1, zero);
        var sum = lob_bar(s2 + t2, zero);
        let count = (cols / 8u) * 8u;
        var k = count;
        loop {
            if (k >= cols) {
                break;
            }
            let prod = lob_mul(weight[row * cols + k], input[k], zero);
            sum = lob_bar(sum + prod, zero);
            k = k + 1u;
        }
        output[row] = sum;
    }
}
