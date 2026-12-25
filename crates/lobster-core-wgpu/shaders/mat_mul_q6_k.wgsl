// Produto matriz-matriz/vetor com peso Q6_K consumido bloco a bloco.
// Mesmo contrato de parâmetros do shader genérico:
// p[1]=rows, p[2]=cols, p[3]=batch, p[4]=row_bytes.
// Blocos Q6_K têm 210 bytes (não múltiplo de 4), então leituras de 32 bits
// usam a extração little-endian segura entre palavras.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<u32>;
@group(0) @binding(2) var<storage, read_write> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> reduction: array<f32, 64>;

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

fn chunk_q6_k(offset: u32, sub: u32, x4: u32) -> f32 {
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
    var acc = 0.0;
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
        acc = acc + dot(q, input[x4 + k]) * sc;
    }
    return acc * d;
}

fn block_reduce(value: f32, tid: u32) -> f32 {
    reduction[tid] = value;
    workgroupBarrier();
    if (tid < 32u) {
        reduction[tid] = reduction[tid] + reduction[tid + 32u];
    }
    workgroupBarrier();
    if (tid < 16u) {
        reduction[tid] = reduction[tid] + reduction[tid + 16u];
    }
    workgroupBarrier();
    if (tid < 8u) {
        reduction[tid] = reduction[tid] + reduction[tid + 8u];
    }
    workgroupBarrier();
    if (tid < 4u) {
        reduction[tid] = reduction[tid] + reduction[tid + 4u];
    }
    workgroupBarrier();
    if (tid < 2u) {
        reduction[tid] = reduction[tid] + reduction[tid + 2u];
    }
    workgroupBarrier();
    if (tid < 1u) {
        reduction[tid] = reduction[tid] + reduction[tid + 1u];
    }
    workgroupBarrier();
    return reduction[0];
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let token = wid.y;
    let rows = params.p[1];
    let cols = params.p[2];
    let batch = params.p[3];
    let row_bytes = params.p[4];
    if (row >= rows || token >= batch) {
        return;
    }
    let chunks = cols / 32u;
    let row_offset = row * row_bytes;
    let x_base4 = (token * cols) >> 2u;
    let tid = lid.x;
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 3u;
        let sub = chunk & 7u;
        sum = sum + chunk_q6_k(
            row_offset + block * 210u,
            sub,
            x_base4 + chunk * 8u,
        );
        chunk = chunk + 64u;
    }
    let total = block_reduce(sum, tid);
    if (tid == 0u) {
        output[token * rows + row] = total;
    }
}
