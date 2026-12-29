// Produto matriz-matriz com peso quantizado consumido bloco a bloco.
// dtype: 0 = Q8_0, 1 = Q4_0, 2 = Q4_K, 3 = Q6_K, 4 = Q5_K.
// Cada grupo de trabalho (64 threads) processa uma linha de saída para um token.
// O trabalho é dividido em blocos de 32 valores; cada thread consome um bloco
// de 32 valores por iteração e reduz o somatório parcial no final. Assim todas
// as threads trabalham mesmo quando a linha tem poucos blocos de 256 valores.
// O peso é lido em palavras de 32 bits e a entrada em vetores de 4 f32.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<u32>;
@group(0) @binding(2) var<storage, read_write> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> reduction: array<f32, 32>;

fn read_u8(byte_index: u32) -> u32 {
    let word = weight[byte_index >> 2u];
    return (word >> ((byte_index & 3u) * 8u)) & 0xffu;
}

// Lê 4 bytes little-endian a partir de um índice de byte possivelmente
// desalinhado. Contratos dos chamadores: os 4 bytes pertencem a um bloco
// válido e o buffer tem padding até o próximo múltiplo de 4, então
// `word + 1` existe sempre que a leitura cruza palavras.
fn read_u32_le(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift == 0u) {
        return weight[word];
    }
    return (weight[word] >> shift) | (weight[word + 1u] << (32u - shift));
}

// Lê 2 bytes little-endian de um cabeçalho F16 dentro do buffer.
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

// Converte um padrão binary16 (bits em u32) para f32, incluindo subnormais,
// infinito e NaN, sem depender da extensão shader-f16.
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

fn signed_bytes(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((i32(word & 0xffu) ^ 128) - 128),
        f32((i32((word >> 8u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 16u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 24u) & 0xffu) ^ 128) - 128),
    );
}

// Extrai escala e mínimo de 6 bits do índice `j` (0..8) do bloco Q4_K.
fn scale_min(scales_base: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let scale = read_u8(scales_base + j) & 63u;
        let min = read_u8(scales_base + j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = read_u8(scales_base + j + 4u);
    let sjm4 = read_u8(scales_base + j - 4u);
    let sj = read_u8(scales_base + j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn chunk_q8(offset: u32, x4: u32) -> f32 {
    let d = f16_to_f32(read_u16_le(offset));
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = read_u32_le(offset + 2u + k * 4u);
        acc = acc + dot(signed_bytes(word), input[x4 + k]);
    }
    return acc * d;
}

fn chunk_q4_0(offset: u32, x4: u32) -> f32 {
    let d = f16_to_f32(read_u16_le(offset));
    let bias = vec4<f32>(8.0);
    var acc = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let word = read_u32_le(offset + 2u + k * 4u);
        let low = nibbles_low(word) - bias;
        let high = nibbles_high(word) - bias;
        acc = acc + dot(low, input[x4 + k]) + dot(high, input[x4 + 4u + k]);
    }
    return acc * d;
}

fn chunk_q4_k(offset: u32, sub: u32, x4: u32) -> f32 {
    let d = f16_to_f32(read_u16_le(offset));
    let dmin = f16_to_f32(read_u16_le(offset + 2u));
    let group = sub >> 1u;
    let high = sub & 1u;
    let sc = scale_min(offset + 4u, group * 2u + high);
    let qs_base = offset + 16u + group * 32u;
    var acc = 0.0;
    var sum_x = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = read_u32_le(qs_base + k * 4u);
        var q: vec4<f32>;
        if (high == 0u) {
            q = nibbles_low(word);
        } else {
            q = nibbles_high(word);
        }
        let xv = input[x4 + k];
        acc = acc + dot(q, xv);
        sum_x = sum_x + xv.x + xv.y + xv.z + xv.w;
    }
    return acc * (d * sc.x) - sum_x * (dmin * sc.y);
}

// Bloco Q5_K: d/dmin (0..4), escalas/mínimos (4..16), qh (16..48, bit `sub`
// do byte `lane`), qs (48..176, 4 grupos de 32 bytes com nibbles pares no
// baixo e ímpares no alto). `sub` é o sub-bloco de 32 valores (0..8).
fn chunk_q5_k(offset: u32, sub: u32, x4: u32) -> f32 {
    let d = f16_to_f32(read_u16_le(offset));
    let dmin = f16_to_f32(read_u16_le(offset + 2u));
    let group = sub >> 1u;
    let high = sub & 1u;
    let sc = scale_min(offset + 4u, sub);
    let qs_base = offset + 48u + group * 32u;
    let qh_base = offset + 16u;
    var acc = 0.0;
    var sum_x = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = read_u32_le(qs_base + k * 4u);
        let bits = read_u32_le(qh_base + k * 4u) >> sub;
        let fifth = vec4<f32>(
            f32(bits & 1u),
            f32((bits >> 8u) & 1u),
            f32((bits >> 16u) & 1u),
            f32((bits >> 24u) & 1u),
        ) * 16.0;
        var q: vec4<f32>;
        if (high == 0u) {
            q = nibbles_low(word) + fifth;
        } else {
            q = nibbles_high(word) + fifth;
        }
        let xv = input[x4 + k];
        acc = acc + dot(q, xv);
        sum_x = sum_x + xv.x + xv.y + xv.z + xv.w;
    }
    return acc * (d * sc.x) - sum_x * (dmin * sc.y);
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
    return reduction[0];
}

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let token = wid.y;
    let dtype = params.p[0];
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
        let x4 = x_base4 + chunk * 8u;
        if (dtype == 0u) {
            sum = sum + chunk_q8(row_offset + chunk * 34u, x4);
        } else if (dtype == 1u) {
            sum = sum + chunk_q4_0(row_offset + chunk * 18u, x4);
        } else if (dtype == 2u) {
            let block = chunk >> 3u;
            let sub = chunk & 7u;
            sum = sum + chunk_q4_k(row_offset + block * 144u, sub, x4);
        } else if (dtype == 3u) {
            let block = chunk >> 3u;
            let sub = chunk & 7u;
            sum = sum + chunk_q6_k(row_offset + block * 210u, sub, x4);
        } else {
            let block = chunk >> 3u;
            let sub = chunk & 7u;
            sum = sum + chunk_q5_k(row_offset + block * 176u, sub, x4);
        }
        chunk = chunk + 32u;
    }
    let total = block_reduce(sum, tid);
    if (tid == 0u) {
        output[token * rows + row] = total;
    }
}
