// Produto matriz-matriz em lote pequeno com peso Q4_K: até 4 tokens por grupo.
// Mesmo contrato de parâmetros do shader de um token:
// p[1]=rows, p[2]=cols, p[3]=batch, p[4]=row_bytes.
//
// Cada grupo de trabalho (32 threads) processa 2 linhas e até 4 tokens:
// o bloco Q4_K é decodificado uma vez por linha (cargas vec4<u32>) e
// multiplicado apenas pelos tokens ativos do grupo (`tokens = min(4, batch -
// base)`); os blocos de token além de `tokens` são saltados por ramos
// uniformes. A soma dos valores da entrada (`sum_l`/`sum_h`) é a mesma para as
// duas linhas e é calculada uma vez por token. É o mesmo arranjo do kernel de
// um token (grupos de 64 valores, 32 threads por par de linhas), estendido
// para tokens; os resultados são idênticos aos do kernel de um token (mesma
// árvore de soma).
// Layout do peso: blocos Q4_K de 144 bytes = 9 vec4<u32>; o primeiro vec4
// traz d/dmin (x) e os 12 bytes de escalas (y, z, w); os 8 seguintes são os
// qs. `row_bytes` é múltiplo de 16 (144 × blocos), então o índice em vec4 é
// exato e o binding pode ser lido como vec4.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

// 2 linhas × 4 tokens × 32 parciais: [linha][token][thread].
var<workgroup> partials: array<f32, 256>;

fn f16_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    var exp = (h >> 10u) & 0x1fu;
    var mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        var e = 113u;
        loop {
            mant = mant << 1u;
            e = e - 1u;
            if ((mant & 0x400u) != 0u) {
                break;
            }
        }
        mant = mant & 0x3ffu;
        return bitcast<f32>(sign | (e << 23u) | (mant << 13u));
    }
    if (exp == 31u) {
        return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn nibbles_low(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(word & 15u),
        f32((word >> 8u) & 15u),
        f32((word >> 16u) & 15u),
        f32((word >> 24u) & 15u),
    );
}

fn nibbles_high(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((word >> 4u) & 15u),
        f32((word >> 12u) & 15u),
        f32((word >> 20u) & 15u),
        f32((word >> 28u) & 15u),
    );
}

// Extrai o byte `j` (0..11) do vetor de escalas armazenado em head.y/z/w.
fn scale_byte(head: vec4<u32>, j: u32) -> u32 {
    var word = head.w;
    var shift = (j - 8u) * 8u;
    if (j < 4u) {
        word = head.y;
        shift = j * 8u;
    } else if (j < 8u) {
        word = head.z;
        shift = (j - 4u) * 8u;
    }
    return (word >> shift) & 0xffu;
}

fn scale_min(head: vec4<u32>, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let scale = scale_byte(head, j) & 63u;
        let min = scale_byte(head, j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = scale_byte(head, j + 4u);
    let sjm4 = scale_byte(head, j - 4u);
    let sj = scale_byte(head, j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn sum4(v: vec4<f32>) -> f32 {
    return v.x + v.y + v.z + v.w;
}

// Acumula um grupo de 64 valores das linhas A e B para os `tokens` tokens
// ativos. Devolve (linha A, linha B) com um valor por token: o grupo já é
// combinado com d/dmin e escalas par/ímpar, como no kernel de um token.
fn group_pair(
    head_a: vec4<u32>,
    qa_a: vec4<u32>,
    qb_a: vec4<u32>,
    head_b: vec4<u32>,
    qa_b: vec4<u32>,
    qb_b: vec4<u32>,
    g: u32,
    tokens: u32,
    x0: u32,
    x1: u32,
    x2: u32,
    x3: u32,
) -> array<vec4<f32>, 2> {
    var acc_la = vec4<f32>(0.0);
    var acc_ha = vec4<f32>(0.0);
    var acc_lb = vec4<f32>(0.0);
    var acc_hb = vec4<f32>(0.0);
    var sum_l = vec4<f32>(0.0);
    var sum_h = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        var word_a = qa_a[k];
        var word_b = qa_b[k];
        if (k >= 4u) {
            word_a = qb_a[k - 4u];
            word_b = qb_b[k - 4u];
        }
        let lo_a = nibbles_low(word_a);
        let hi_a = nibbles_high(word_a);
        let lo_b = nibbles_low(word_b);
        let hi_b = nibbles_high(word_b);
        let xa = input[x0 + k];
        let ya = input[x0 + 8u + k];
        acc_la.x = acc_la.x + dot(lo_a, xa);
        acc_ha.x = acc_ha.x + dot(hi_a, ya);
        acc_lb.x = acc_lb.x + dot(lo_b, xa);
        acc_hb.x = acc_hb.x + dot(hi_b, ya);
        sum_l.x = sum_l.x + sum4(xa);
        sum_h.x = sum_h.x + sum4(ya);
        if (tokens > 1u) {
            let xb = input[x1 + k];
            let yb = input[x1 + 8u + k];
            acc_la.y = acc_la.y + dot(lo_a, xb);
            acc_ha.y = acc_ha.y + dot(hi_a, yb);
            acc_lb.y = acc_lb.y + dot(lo_b, xb);
            acc_hb.y = acc_hb.y + dot(hi_b, yb);
            sum_l.y = sum_l.y + sum4(xb);
            sum_h.y = sum_h.y + sum4(yb);
        }
        if (tokens > 2u) {
            let xc = input[x2 + k];
            let yc = input[x2 + 8u + k];
            acc_la.z = acc_la.z + dot(lo_a, xc);
            acc_ha.z = acc_ha.z + dot(hi_a, yc);
            acc_lb.z = acc_lb.z + dot(lo_b, xc);
            acc_hb.z = acc_hb.z + dot(hi_b, yc);
            sum_l.z = sum_l.z + sum4(xc);
            sum_h.z = sum_h.z + sum4(yc);
        }
        if (tokens > 3u) {
            let xd = input[x3 + k];
            let yd = input[x3 + 8u + k];
            acc_la.w = acc_la.w + dot(lo_a, xd);
            acc_ha.w = acc_ha.w + dot(hi_a, yd);
            acc_lb.w = acc_lb.w + dot(lo_b, xd);
            acc_hb.w = acc_hb.w + dot(hi_b, yd);
            sum_l.w = sum_l.w + sum4(xd);
            sum_h.w = sum_h.w + sum4(yd);
        }
    }
    let d_a = f16_to_f32(head_a.x & 0xffffu);
    let dmin_a = f16_to_f32(head_a.x >> 16u);
    let even_a = scale_min(head_a, g * 2u);
    let odd_a = scale_min(head_a, g * 2u + 1u);
    let d_b = f16_to_f32(head_b.x & 0xffffu);
    let dmin_b = f16_to_f32(head_b.x >> 16u);
    let even_b = scale_min(head_b, g * 2u);
    let odd_b = scale_min(head_b, g * 2u + 1u);
    let es_a = d_a * even_a.x;
    let em_a = dmin_a * even_a.y;
    let os_a = d_a * odd_a.x;
    let om_a = dmin_a * odd_a.y;
    let es_b = d_b * even_b.x;
    let em_b = dmin_b * even_b.y;
    let os_b = d_b * odd_b.x;
    let om_b = dmin_b * odd_b.y;
    let out_a = vec4<f32>(
        acc_la.x * es_a - sum_l.x * em_a + acc_ha.x * os_a - sum_h.x * om_a,
        acc_la.y * es_a - sum_l.y * em_a + acc_ha.y * os_a - sum_h.y * om_a,
        acc_la.z * es_a - sum_l.z * em_a + acc_ha.z * os_a - sum_h.z * om_a,
        acc_la.w * es_a - sum_l.w * em_a + acc_ha.w * os_a - sum_h.w * om_a,
    );
    let out_b = vec4<f32>(
        acc_lb.x * es_b - sum_l.x * em_b + acc_hb.x * os_b - sum_h.x * om_b,
        acc_lb.y * es_b - sum_l.y * em_b + acc_hb.y * os_b - sum_h.y * om_b,
        acc_lb.z * es_b - sum_l.z * em_b + acc_hb.z * os_b - sum_h.z * om_b,
        acc_lb.w * es_b - sum_l.w * em_b + acc_hb.w * os_b - sum_h.w * om_b,
    );
    return array<vec4<f32>, 2>(out_a, out_b);
}

// Reduz as 32 parciais de cada uma das 8 séries (linha, token).
fn reduce_partials(tid: u32) {
    workgroupBarrier();
    var stride = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            for (var s = 0u; s < 8u; s = s + 1u) {
                let base = s * 32u;
                partials[base + tid] = partials[base + tid] + partials[base + tid + stride];
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
}

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row_a = wid.x * 2u;
    let row_b = row_a + 1u;
    let base = wid.y * 4u;
    let rows = params.p[1];
    let cols = params.p[2];
    let batch = params.p[3];
    let row_bytes = params.p[4];
    if (row_a >= rows || base >= batch) {
        return;
    }
    let has_b = row_b < rows;
    let tokens = min(4u, batch - base);
    let chunks = cols / 64u;
    let base_a = (row_a * row_bytes) >> 4u;
    let base_b = (row_b * row_bytes) >> 4u;
    let t0 = base;
    let t1 = min(base + 1u, batch - 1u);
    let t2 = min(base + 2u, batch - 1u);
    let t3 = min(base + 3u, batch - 1u);
    let x0_base = (t0 * cols) >> 2u;
    let x1_base = (t1 * cols) >> 2u;
    let x2_base = (t2 * cols) >> 2u;
    let x3_base = (t3 * cols) >> 2u;
    let tid = lid.x;
    var out_a = vec4<f32>(0.0);
    var out_b = vec4<f32>(0.0);
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk / 4u;
        let g = chunk & 3u;
        let block_a = base_a + block * 9u;
        let head_a = weight[block_a];
        let qa_a = weight[block_a + 1u + g * 2u];
        let qb_a = weight[block_a + 2u + g * 2u];
        var head_b = vec4<u32>(0u);
        var qa_b = vec4<u32>(0u);
        var qb_b = vec4<u32>(0u);
        if (has_b) {
            let block_b = base_b + block * 9u;
            head_b = weight[block_b];
            qa_b = weight[block_b + 1u + g * 2u];
            qb_b = weight[block_b + 2u + g * 2u];
        }
        let step = chunk * 16u;
        let pair = group_pair(
            head_a,
            qa_a,
            qb_a,
            head_b,
            qa_b,
            qb_b,
            g,
            tokens,
            x0_base + step,
            x1_base + step,
            x2_base + step,
            x3_base + step,
        );
        out_a = out_a + pair[0];
        out_b = out_b + pair[1];
        chunk = chunk + 32u;
    }
    partials[tid] = out_a.x;
    partials[32u + tid] = out_a.y;
    partials[64u + tid] = out_a.z;
    partials[96u + tid] = out_a.w;
    partials[128u + tid] = out_b.x;
    partials[160u + tid] = out_b.y;
    partials[192u + tid] = out_b.z;
    partials[224u + tid] = out_b.w;
    reduce_partials(tid);
    if (tid == 0u) {
        if (base < batch) {
            output[base * rows + row_a] = partials[0u];
            if (has_b) {
                output[base * rows + row_b] = partials[128u];
            }
        }
        if (base + 1u < batch) {
            output[(base + 1u) * rows + row_a] = partials[32u];
            if (has_b) {
                output[(base + 1u) * rows + row_b] = partials[160u];
            }
        }
        if (base + 2u < batch) {
            output[(base + 2u) * rows + row_a] = partials[64u];
            if (has_b) {
                output[(base + 2u) * rows + row_b] = partials[192u];
            }
        }
        if (base + 3u < batch) {
            output[(base + 3u) * rows + row_a] = partials[96u];
            if (has_b) {
                output[(base + 3u) * rows + row_b] = partials[224u];
            }
        }
    }
}
