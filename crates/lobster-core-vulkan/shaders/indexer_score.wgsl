// Pontuação dos blocos completos do indexador QSA:
// `score[bloco] = sum_h max(dot(query[h], pooled[bloco]), 0) * scale`.
// Espelha `qwen4::simd::indexer_score` (AVX2/FMA) do CPU quando `dim` é
// múltiplo de 8: oito acumuladores com FMA por elemento e soma horizontal na
// ordem do `hsum_ps`; fora desse múltiplo cai na soma linear escalar com
// multiplicação separada (`lob_mul`). Cada grupo de trabalho (64 threads)
// pontua um bloco; a thread `h` calcula a cabeça `h` e a thread 0 soma as
// contribuições na ordem das cabeças.
// p[0]=n_heads, p[1]=dim, p[2]=blocks, p[3]=scale (bits f32).
// slots: 0=query [n_heads*dim], 1=pooled [max_blocks*dim], 2=scores [blocks].

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> query: array<f32>;
@group(0) @binding(2) var<storage, read> pooled: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;

var<workgroup> contrib: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_heads = params.p[0];
    let dim = params.p[1];
    let blocks = params.p[2];
    let scale = bitcast<f32>(params.p[3]);
    let block = wid.x;
    if (block >= blocks) {
        return;
    }
    let tid = lid.x;
    if (tid < n_heads) {
        let q_base = tid * dim;
        let p_base = block * dim;
        let zero = params.p[15];
        var dot = 0.0;
        if (dim % 8u == 0u) {
            var a0 = 0.0;
            var a1 = 0.0;
            var a2 = 0.0;
            var a3 = 0.0;
            var a4 = 0.0;
            var a5 = 0.0;
            var a6 = 0.0;
            var a7 = 0.0;
            var index = 0u;
            loop {
                if (index + 8u > dim) {
                    break;
                }
                a0 = lob_bar(fma(query[q_base + index], pooled[p_base + index], a0), zero);
                a1 = lob_bar(fma(query[q_base + index + 1u], pooled[p_base + index + 1u], a1), zero);
                a2 = lob_bar(fma(query[q_base + index + 2u], pooled[p_base + index + 2u], a2), zero);
                a3 = lob_bar(fma(query[q_base + index + 3u], pooled[p_base + index + 3u], a3), zero);
                a4 = lob_bar(fma(query[q_base + index + 4u], pooled[p_base + index + 4u], a4), zero);
                a5 = lob_bar(fma(query[q_base + index + 5u], pooled[p_base + index + 5u], a5), zero);
                a6 = lob_bar(fma(query[q_base + index + 6u], pooled[p_base + index + 6u], a6), zero);
                a7 = lob_bar(fma(query[q_base + index + 7u], pooled[p_base + index + 7u], a7), zero);
                index = index + 8u;
            }
            let h0 = lob_bar(a0 + a4, zero);
            let h1 = lob_bar(a1 + a5, zero);
            let h2 = lob_bar(a2 + a6, zero);
            let h3 = lob_bar(a3 + a7, zero);
            let s02 = lob_bar(h0 + h2, zero);
            let s13 = lob_bar(h1 + h3, zero);
            dot = lob_bar(s02 + s13, zero);
        } else {
            for (var index = 0u; index < dim; index = index + 1u) {
                dot = lob_bar(
                    dot + lob_mul(query[q_base + index], pooled[p_base + index], zero),
                    zero,
                );
            }
        }
        contrib[tid] = max(dot, 0.0) * scale;
    }
    workgroupBarrier();
    if (tid == 0u) {
        let zero = params.p[15];
        var total = 0.0;
        for (var head = 0u; head < n_heads; head = head + 1u) {
            total = lob_bar(total + contrib[head], zero);
        }
        scores[block] = total;
    }
}
