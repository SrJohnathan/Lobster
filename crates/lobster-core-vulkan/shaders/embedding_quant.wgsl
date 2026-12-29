// Embedding com tabela quantizada: decodifica um elemento por invocação.
// dtype: 0 = Q8_0, 1 = Q4_0, 2 = Q4_K, 3 = Q6_K, 4 = Q5_K.
// Layout: grid [ceil(dim / 64), tokens]; cada saída é um f32 em [tokens, dim].

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> table: array<u32>;
@group(0) @binding(2) var<storage, read_write> tokens: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

fn read_u8(index: u32) -> u32 {
    let word = table[index >> 2u];
    return (word >> ((index & 3u) * 8u)) & 0xffu;
}

fn read_u16(index: u32) -> u32 {
    return read_u8(index) | (read_u8(index + 1u) << 8u);
}

fn read_i8(index: u32) -> i32 {
    let value = i32(read_u8(index));
    return (value ^ 128) - 128;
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

fn scale_min(base: u32, j: u32) -> vec2<u32> {
    if (j < 4u) {
        let scale = read_u8(base + j) & 63u;
        let min = read_u8(base + j + 4u) & 63u;
        return vec2<u32>(scale, min);
    }
    let scale = (read_u8(base + j + 4u) & 0x0fu) | ((read_u8(base + j - 4u) >> 6u) << 4u);
    let min = (read_u8(base + j + 4u) >> 4u) | ((read_u8(base + j) >> 6u) << 4u);
    return vec2<u32>(scale, min);
}

fn decode_q8_0(offset: u32, within: u32) -> f32 {
    let d = f16_to_f32(read_u16(offset));
    return d * f32(read_i8(offset + 2u + within));
}

fn decode_q4_0(offset: u32, within: u32) -> f32 {
    let d = f16_to_f32(read_u16(offset));
    var quant = 0u;
    if (within < 16u) {
        quant = read_u8(offset + 2u + within) & 15u;
    } else {
        quant = read_u8(offset + 2u + (within - 16u)) >> 4u;
    }
    return (f32(quant) - 8.0) * d;
}

fn decode_q4_k(offset: u32, within: u32) -> f32 {
    let d = f16_to_f32(read_u16(offset));
    let dmin = f16_to_f32(read_u16(offset + 2u));
    let group = within / 64u;
    let rem = within % 64u;
    let low = rem < 32u;
    let l = rem % 32u;
    let byte = read_u8(offset + 16u + group * 32u + l);
    var quant = 0u;
    var j = 0u;
    if (low) {
        quant = byte & 15u;
        j = group * 2u;
    } else {
        quant = byte >> 4u;
        j = group * 2u + 1u;
    }
    let sc = scale_min(offset + 4u, j);
    return d * f32(sc.x) * f32(quant) - dmin * f32(sc.y);
}

fn decode_q5_k(offset: u32, within: u32) -> f32 {
    let d = f16_to_f32(read_u16(offset));
    let dmin = f16_to_f32(read_u16(offset + 2u));
    let group = within / 64u;
    let rem = within % 64u;
    let low = rem < 32u;
    let l = rem % 32u;
    let byte = read_u8(offset + 48u + group * 32u + l);
    var quant = 0u;
    var j = 0u;
    if (low) {
        quant = byte & 15u;
        j = group * 2u;
    } else {
        quant = byte >> 4u;
        j = group * 2u + 1u;
    }
    let fifth = (read_u8(offset + 16u + l) >> j) & 1u;
    let sc = scale_min(offset + 4u, j);
    return d * f32(sc.x) * f32(quant + 16u * fifth) - dmin * f32(sc.y);
}

fn decode_q6_k(offset: u32, within: u32) -> f32 {
    let d = f16_to_f32(read_u16(offset + 208u));
    let half = within / 128u;
    let rem = within % 128u;
    let quadrant = rem / 32u;
    let l = rem % 32u;
    let sub = l / 16u;
    let qh_byte = read_u8(offset + 128u + half * 32u + l);
    let ql_base = offset + half * 64u;
    let ql_low = read_u8(ql_base + l);
    let ql_high = read_u8(ql_base + 32u + l);
    var quant = 0u;
    if (quadrant == 0u) {
        quant = (ql_low & 15u) | ((qh_byte & 3u) << 4u);
    } else if (quadrant == 1u) {
        quant = (ql_high & 15u) | (((qh_byte >> 2u) & 3u) << 4u);
    } else if (quadrant == 2u) {
        quant = (ql_low >> 4u) | (((qh_byte >> 4u) & 3u) << 4u);
    } else {
        quant = (ql_high >> 4u) | (((qh_byte >> 6u) & 3u) << 4u);
    }
    let scale = read_i8(offset + 192u + half * 8u + sub + quadrant * 2u);
    return d * f32(scale) * (f32(quant) - 32.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dtype = params.p[0];
    let dim = params.p[1];
    let count = params.p[2];
    let row_bytes = params.p[3];
    let block_values = params.p[4];
    let block_bytes = params.p[5];
    let column = gid.x;
    let token_index = gid.y;
    if (column >= dim || token_index >= count) {
        return;
    }
    let token = tokens[token_index];
    let block = column / block_values;
    let within = column % block_values;
    let offset = token * row_bytes + block * block_bytes;
    var value = 0.0;
    if (dtype == 0u) {
        value = decode_q8_0(offset, within);
    } else if (dtype == 1u) {
        value = decode_q4_0(offset, within);
    } else if (dtype == 2u) {
        value = decode_q4_k(offset, within);
    } else if (dtype == 3u) {
        value = decode_q6_k(offset, within);
    } else {
        value = decode_q5_k(offset, within);
    }
    output[token_index * dim + column] = value;
}
