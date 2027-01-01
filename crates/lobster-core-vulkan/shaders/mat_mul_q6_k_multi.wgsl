// Produto matriz-matriz em lote com peso Q6_K: até 4 tokens por grupo.
// Mesmo contrato de parâmetros do shader de um token:
// p[1]=rows, p[2]=cols, p[3]=batch, p[4]=row_bytes.
// O bloco de peso é decodificado uma vez e multiplicado pelos 4 tokens do
// grupo. Tokens além de `batch` repetem o último token na leitura e não são
// escritos. A ordem de soma por token é a mesma do shader de um token.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<u32>;
@group(0) @binding(2) var<storage, read_write> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> reduction: array<f32, 256>;

fn read_u8(byte_index: u32) -> u32 {
    let word = weight[byte_index >> 2u];
    return (word >> ((byte_index & 3u) * 8u)) & 0xffu;
}

fn read_u32_le(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift == 0u) {
        return weight[word];
    }
    return (weight[word] >> shift) | (weight[word + 1u] << (32u - shift));
}

fn read_u16_le(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift <= 16u) {
        return (weight[word] >> shift) & 0xffffu;
    }
    return ((weight[word] >> shift) | (weight[word + 1u] << (32u - shift))) & 0xffffu;
}

fn read_i8_as_f32(byte_index: u32) -> f32 {
    let value = i32(read_u8(byte_index));
    return f32((value ^ 128) - 128);
}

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

fn q6_quarter(ql_word: u32, qh_word: u32, byte: u32, nibble_shift: u32, qh_shift: u32) -> f32 {
    let ql = (ql_word >> (byte * 8u + nibble_shift)) & 15u;
    let qh = (qh_word >> (byte * 8u + qh_shift)) & 3u;
    return f32(i32(ql | (qh << 4u)) - 32);
}

// Contribuição de um chunk Q6_K (32 valores) para os `tokens` ativos do grupo.
fn chunk_q6_k_multi(
    offset: u32,
    sub: u32,
    tokens: u32,
    x0: u32,
    x1: u32,
    x2: u32,
    x3: u32,
) -> vec4<f32> {
    let d = f16_to_f32(read_u16_le(offset + 208u));
    let half = sub >> 2u;
    let quartet = sub & 3u;
    let ql_base = offset + half * 64u + (quartet & 1u) * 32u;
    let qh_base = offset + 128u + half * 32u;
    let nibble_shift = (quartet >> 1u) * 4u;
    let qh_shift = quartet * 2u;
    let sc_base = offset + 192u + half * 8u + quartet * 2u;
    let sc0 = read_i8_as_f32(sc_base);
    let sc1 = read_i8_as_f32(sc_base + 1u);
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let ql_word = read_u32_le(ql_base + k * 4u);
        let qh_word = read_u32_le(qh_base + k * 4u);
        let q = vec4<f32>(
            q6_quarter(ql_word, qh_word, 0u, nibble_shift, qh_shift),
            q6_quarter(ql_word, qh_word, 1u, nibble_shift, qh_shift),
            q6_quarter(ql_word, qh_word, 2u, nibble_shift, qh_shift),
            q6_quarter(ql_word, qh_word, 3u, nibble_shift, qh_shift),
        );
        var sc = sc0;
        if (k >= 4u) {
            sc = sc1;
        }
        acc.x = acc.x + dot(q, input[x0 + k]) * sc;
        if (tokens > 1u) {
            acc.y = acc.y + dot(q, input[x1 + k]) * sc;
        }
        if (tokens > 2u) {
            acc.z = acc.z + dot(q, input[x2 + k]) * sc;
        }
        if (tokens > 3u) {
            acc.w = acc.w + dot(q, input[x3 + k]) * sc;
        }
    }
    return acc * d;
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let base = wid.y * 4u;
    let rows = params.p[1];
    let cols = params.p[2];
    let batch = params.p[3];
    let row_bytes = params.p[4];
    if (row >= rows || base >= batch) {
        return;
    }
    let tokens = min(4u, batch - base);
    let t0 = base;
    let t1 = min(base + 1u, batch - 1u);
    let t2 = min(base + 2u, batch - 1u);
    let t3 = min(base + 3u, batch - 1u);
    let x0_base = (t0 * cols) >> 2u;
    let x1_base = (t1 * cols) >> 2u;
    let x2_base = (t2 * cols) >> 2u;
    let x3_base = (t3 * cols) >> 2u;
    let chunks = cols / 32u;
    let row_offset = row * row_bytes;
    let tid = lid.x;
    var sum = vec4<f32>(0.0);
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 3u;
        let sub = chunk & 7u;
        let offset = row_offset + block * 210u;
        let step = chunk * 8u;
        sum = sum
            + chunk_q6_k_multi(
                offset,
                sub,
                tokens,
                x0_base + step,
                x1_base + step,
                x2_base + step,
                x3_base + step,
            );
        chunk = chunk + 64u;
    }
    reduction[tid] = sum.x;
    reduction[64u + tid] = sum.y;
    reduction[128u + tid] = sum.z;
    reduction[192u + tid] = sum.w;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            reduction[tid] = reduction[tid] + reduction[tid + stride];
            reduction[64u + tid] = reduction[64u + tid] + reduction[64u + tid + stride];
            reduction[128u + tid] = reduction[128u + tid] + reduction[128u + tid + stride];
            reduction[192u + tid] = reduction[192u + tid] + reduction[192u + tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        if (base < batch) {
            output[base * rows + row] = reduction[0];
        }
        if (base + 1u < batch) {
            output[(base + 1u) * rows + row] = reduction[64];
        }
        if (base + 2u < batch) {
            output[(base + 2u) * rows + row] = reduction[128];
        }
        if (base + 3u < batch) {
            output[(base + 3u) * rows + row] = reduction[192];
        }
    }
}
