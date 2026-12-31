// Fecha um bloco do indexador QSA: média das `kpool` chaves cruas, RMSNorm
// com `k_norm` e RoPE Neox na posição do primeiro membro, gravando a chave
// agrupada na linha `block` de `pooled`. Espelha `Indexer::record_key` +
// `math::rms_norm_into` + `math::rope_neox` do CPU (soma dos membros na ordem
// cronológica, soma de quadrados linear com multiplicação separada, escala
// determinística e pares `(i, i + rope_dim/2)` nas primeiras `rope_dim`
// dimensões).
// p[0]=dim, p[1]=kpool, p[2]=first, p[3]=rope_dim, p[4]=epsilon (bits f32),
// p[5]=inv_kpool (bits f32), p[6]=block.
// slots: 0=raw [capacity*dim], 1=weight [dim], 2=table [rope_dim],
// 3=pooled [max_blocks*dim].
// Um grupo de trabalho (128 threads) por bloco: cada thread calcula a média
// de uma dimensão (mesma ordem dos membros), guarda em memória de grupo e a
// thread 0 fecha a soma de quadrados na ordem crescente das dimensões; depois
// da barreira as threads aplicam escala, gama e RoPE. `dim` é limitado a 256
// pelo plano (`MAX_DIM`).

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> raw: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> table: array<f32>;
@group(0) @binding(4) var<storage, read_write> pooled: array<f32>;

var<workgroup> means: array<f32, 256>;
var<workgroup> scale_wg: f32;

// Média dos `kpool` membros do bloco para a dimensão `i`.
fn pooled_mean(first: u32, dim: u32, kpool: u32, inv: f32, i: u32, zero: u32) -> f32 {
    var sum = 0.0;
    for (var member = 0u; member < kpool; member = member + 1u) {
        sum = lob_bar(sum + raw[(first + member) * dim + i], zero);
    }
    return sum * inv;
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let dim = params.p[0];
    let kpool = params.p[1];
    let first = params.p[2];
    let rope_dim = params.p[3];
    let epsilon = bitcast<f32>(params.p[4]);
    let inv = bitcast<f32>(params.p[5]);
    let block = params.p[6];
    let zero = params.p[15];
    for (var i = tid; i < dim; i = i + 128u) {
        means[i] = pooled_mean(first, dim, kpool, inv, i, zero);
    }
    workgroupBarrier();
    if (tid == 0u) {
        var sum_sq = 0.0;
        var i = 0u;
        loop {
            if (i + 7u >= dim) {
                break;
            }
            let v0 = means[i];
            let v1 = means[i + 1u];
            let v2 = means[i + 2u];
            let v3 = means[i + 3u];
            let v4 = means[i + 4u];
            let v5 = means[i + 5u];
            let v6 = means[i + 6u];
            let v7 = means[i + 7u];
            sum_sq = lob_bar(sum_sq + lob_mul(v0, v0, zero), zero);
            sum_sq = lob_bar(sum_sq + lob_mul(v1, v1, zero), zero);
            sum_sq = lob_bar(sum_sq + lob_mul(v2, v2, zero), zero);
            sum_sq = lob_bar(sum_sq + lob_mul(v3, v3, zero), zero);
            sum_sq = lob_bar(sum_sq + lob_mul(v4, v4, zero), zero);
            sum_sq = lob_bar(sum_sq + lob_mul(v5, v5, zero), zero);
            sum_sq = lob_bar(sum_sq + lob_mul(v6, v6, zero), zero);
            sum_sq = lob_bar(sum_sq + lob_mul(v7, v7, zero), zero);
            i = i + 8u;
        }
        loop {
            if (i >= dim) {
                break;
            }
            let v = means[i];
            sum_sq = lob_bar(sum_sq + lob_mul(v, v, zero), zero);
            i = i + 1u;
        }
        let mean = lob_div(sum_sq, f32(dim));
        scale_wg = lob_inv_sqrt(mean + epsilon, zero);
    }
    workgroupBarrier();
    let scale = scale_wg;
    let out_base = block * dim;
    let half = rope_dim / 2u;
    for (var i = tid; i < half; i = i + 128u) {
        let a = lob_mul(lob_mul(means[i], scale, zero), weight[i], zero);
        let b = lob_mul(lob_mul(means[i + half], scale, zero), weight[i + half], zero);
        let cos_v = table[i];
        let sin_v = table[half + i];
        pooled[out_base + i] = lob_mul(a, cos_v, zero) - lob_mul(b, sin_v, zero);
        pooled[out_base + i + half] = lob_mul(a, sin_v, zero) + lob_mul(b, cos_v, zero);
    }
    for (var i = rope_dim + tid; i < dim; i = i + 128u) {
        pooled[out_base + i] = lob_mul(lob_mul(means[i], scale, zero), weight[i], zero);
    }
}
