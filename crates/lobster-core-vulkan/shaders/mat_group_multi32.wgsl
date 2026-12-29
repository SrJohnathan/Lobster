// Variante do mat_group_multi com workgroup de 32 threads: cada thread
// processa o dobro de chunks (passo 32) com arvore de reducao de 5 niveis.
// Produtos agrupados num unico despacho (ate 3 pesos sobre a mesma entrada),
// com epilogo opcional de SwiGLU (gate/up) ou soma residual.
// p[0]=quantidade de produtos, p[1]=modo (0=grupo, 1=swiglu, 2=add residual,
// 3=swiglu+add nao usado), p[2..4]=dtype por produto (0=Q8_0, 1=Q4_0, 2=Q4_K,
// 3=Q6_K, 4=denso F32 lido como bits), p[5..7]=linhas por produto,
// p[8..10]=bytes por linha, p[11]=colunas, p[12]=lote.
// Bindings: 1..3 pesos, 4 entrada, 5..7 saidas, 8 residual (modo 2).
// wid.z seleciona o produto no modo grupo; nos modos 1/2 a grade z vale 1.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> w0: array<u32>;
@group(0) @binding(2) var<storage, read> w1: array<u32>;
@group(0) @binding(3) var<storage, read> w2: array<u32>;
@group(0) @binding(4) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out0: array<f32>;
@group(0) @binding(6) var<storage, read_write> out1: array<f32>;
@group(0) @binding(7) var<storage, read_write> out2: array<f32>;
@group(0) @binding(8) var<storage, read> residual: array<f32>;

fn read_u8_s0(byte_index: u32) -> u32 {
    let word = w0[byte_index >> 2u];
    return (word >> ((byte_index & 3u) * 8u)) & 0xffu;
}

fn read_u32_le_s0(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift == 0u) {
        return w0[word];
    }
    return (w0[word] >> shift) | (w0[word + 1u] << (32u - shift));
}

fn read_u16_le_s0(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift <= 16u) {
        return (w0[word] >> shift) & 0xffffu;
    }
    return ((w0[word] >> shift) | (w0[word + 1u] << (32u - shift))) & 0xffffu;
}

fn read_i8_as_f32_s0(byte_index: u32) -> f32 {
    let value = i32(read_u8_s0(byte_index));
    return f32((value ^ 128) - 128);
}

fn f16_to_f32_s0(h: u32) -> f32 {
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

fn nibbles_low_s0(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(word & 15u),
        f32((word >> 8u) & 15u),
        f32((word >> 16u) & 15u),
        f32((word >> 24u) & 15u),
    );
}

fn nibbles_high_s0(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((word >> 4u) & 15u),
        f32((word >> 12u) & 15u),
        f32((word >> 20u) & 15u),
        f32((word >> 28u) & 15u),
    );
}

fn signed_bytes_s0(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((i32(word & 0xffu) ^ 128) - 128),
        f32((i32((word >> 8u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 16u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 24u) & 0xffu) ^ 128) - 128),
    );
}

fn scale_min_s0(scales_base: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let scale = read_u8_s0(scales_base + j) & 63u;
        let min = read_u8_s0(scales_base + j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = read_u8_s0(scales_base + j + 4u);
    let sjm4 = read_u8_s0(scales_base + j - 4u);
    let sj = read_u8_s0(scales_base + j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn chunk_q8_multi_s0(offset: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    let d = f16_to_f32_s0(read_u16_le_s0(offset));
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = read_u32_le_s0(offset + 2u + k * 4u);
        let q = signed_bytes_s0(word);
        acc = vec4<f32>(
            acc.x + dot(q, input[x0 + k]),
            acc.y + dot(q, input[x1 + k]),
            acc.z + dot(q, input[x2 + k]),
            acc.w + dot(q, input[x3 + k]),
        );
    }
    return acc * d;
}

fn chunk_q4_0_multi_s0(offset: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    let d = f16_to_f32_s0(read_u16_le_s0(offset));
    let bias = vec4<f32>(8.0);
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let word = read_u32_le_s0(offset + 2u + k * 4u);
        let low = nibbles_low_s0(word) - bias;
        let high = nibbles_high_s0(word) - bias;
        acc = vec4<f32>(
            acc.x + dot(low, input[x0 + k]) + dot(high, input[x0 + 4u + k]),
            acc.y + dot(low, input[x1 + k]) + dot(high, input[x1 + 4u + k]),
            acc.z + dot(low, input[x2 + k]) + dot(high, input[x2 + 4u + k]),
            acc.w + dot(low, input[x3 + k]) + dot(high, input[x3 + 4u + k]),
        );
    }
    return acc * d;
}


// Escala/minimo Q4_K extraidos dos registradores do cabecalho (slot 0).
fn scale_byte_regs_s0(y: u32, z: u32, w: u32, j: u32) -> u32 {
    var word = w;
    var shift = (j - 8u) * 8u;
    if (j < 4u) {
        word = y;
        shift = j * 8u;
    } else if (j < 8u) {
        word = z;
        shift = (j - 4u) * 8u;
    }
    return (word >> shift) & 0xffu;
}

fn scale_min_regs_s0(y: u32, z: u32, w: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let scale = scale_byte_regs_s0(y, z, w, j) & 63u;
        let min = scale_byte_regs_s0(y, z, w, j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = scale_byte_regs_s0(y, z, w, j + 4u);
    let sjm4 = scale_byte_regs_s0(y, z, w, j - 4u);
    let sj = scale_byte_regs_s0(y, z, w, j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn unaligned_s0(prev: u32, next: u32, shift: u32, hi_mask: u32) -> u32 {
    return (prev >> shift) | ((next << 16u) & hi_mask);
}

fn chunk_q4_k_multi_s0(
    offset: u32,
    sub: u32,
    x0: u32,
    x1: u32,
    x2: u32,
    x3: u32,
) -> vec4<f32> {
    let header = offset >> 2u;
    let d = f16_to_f32_s0(w0[header] & 0xffffu);
    let dmin = f16_to_f32_s0(w0[header] >> 16u);
    let group = sub >> 1u;
    let high = sub & 1u;
    let sc = scale_min_regs_s0(w0[header + 1u], w0[header + 2u], w0[header + 3u], group * 2u + high);
    let qs_base = (offset + 16u + group * 32u) >> 2u;
    var acc = vec4<f32>(0.0);
    var sum_x = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = w0[qs_base + k];
        var q: vec4<f32>;
        if (high == 0u) {
            q = nibbles_low_s0(word);
        } else {
            q = nibbles_high_s0(word);
        }
        let y0 = input[x0 + k];
        let y1 = input[x1 + k];
        let y2 = input[x2 + k];
        let y3 = input[x3 + k];
        acc = vec4<f32>(
            acc.x + dot(q, y0),
            acc.y + dot(q, y1),
            acc.z + dot(q, y2),
            acc.w + dot(q, y3),
        );
        sum_x = vec4<f32>(
            sum_x.x + y0.x + y0.y + y0.z + y0.w,
            sum_x.y + y1.x + y1.y + y1.z + y1.w,
            sum_x.z + y2.x + y2.y + y2.z + y2.w,
            sum_x.w + y3.x + y3.y + y3.z + y3.w,
        );
    }
    let scale = d * sc.x;
    let min = dmin * sc.y;
    return acc * scale - sum_x * min;
}

fn q6_quarter_s0(ql_word: u32, qh_word: u32, byte: u32, nibble_shift: u32, qh_shift: u32) -> f32 {
    let ql = (ql_word >> (byte * 8u + nibble_shift)) & 15u;
    let qh = (qh_word >> (byte * 8u + qh_shift)) & 3u;
    return f32(i32(ql | (qh << 4u)) - 32);
}

fn chunk_q6_k_multi_s0(
    offset: u32,
    sub: u32,
    x0: u32,
    x1: u32,
    x2: u32,
    x3: u32,
) -> vec4<f32> {
    // Janela deslizante: cada palavra de ql/qh e lida uma vez e recombinada
    // em registradores, como no kernel dedicado de Q6_K de um token.
    let d = f16_to_f32_s0(read_u16_le_s0(offset + 208u));
    let half = sub >> 2u;
    let quartet = sub & 3u;
    let ql_byte = offset + half * 64u + (quartet & 1u) * 32u;
    let qh_byte = offset + 128u + half * 32u;
    let nibble_shift = (quartet >> 1u) * 4u;
    let qh_shift = quartet * 2u;
    let sc_base = offset + 192u + half * 8u + quartet * 2u;
    let sc0 = read_i8_as_f32_s0(sc_base);
    let sc1 = read_i8_as_f32_s0(sc_base + 1u);
    let shift = (ql_byte & 3u) * 8u;
    let hi_mask = select(0u, 0xffffffffu, shift != 0u);
    let ql0 = ql_byte >> 2u;
    let qh0 = qh_byte >> 2u;
    var acc = vec4<f32>(0.0);
    var pa = w0[ql0];
    var ph = w0[qh0];
    for (var k = 0u; k < 8u; k = k + 1u) {
        let na = w0[ql0 + k + 1u];
        let nh = w0[qh0 + k + 1u];
        let qa = unaligned_s0(pa, na, shift, hi_mask);
        let qh = unaligned_s0(ph, nh, shift, hi_mask);
        pa = na;
        ph = nh;
        let q = vec4<f32>(
            q6_quarter_s0(qa, qh, 0u, nibble_shift, qh_shift),
            q6_quarter_s0(qa, qh, 1u, nibble_shift, qh_shift),
            q6_quarter_s0(qa, qh, 2u, nibble_shift, qh_shift),
            q6_quarter_s0(qa, qh, 3u, nibble_shift, qh_shift),
        );
        var sc = sc0;
        if (k >= 4u) {
            sc = sc1;
        }
        acc = vec4<f32>(
            acc.x + dot(q, input[x0 + k]) * sc,
            acc.y + dot(q, input[x1 + k]) * sc,
            acc.z + dot(q, input[x2 + k]) * sc,
            acc.w + dot(q, input[x3 + k]) * sc,
        );
    }
    return acc * d;
}

fn read_u8_s1(byte_index: u32) -> u32 {
    let word = w1[byte_index >> 2u];
    return (word >> ((byte_index & 3u) * 8u)) & 0xffu;
}

fn read_u32_le_s1(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift == 0u) {
        return w1[word];
    }
    return (w1[word] >> shift) | (w1[word + 1u] << (32u - shift));
}

fn read_u16_le_s1(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift <= 16u) {
        return (w1[word] >> shift) & 0xffffu;
    }
    return ((w1[word] >> shift) | (w1[word + 1u] << (32u - shift))) & 0xffffu;
}

fn read_i8_as_f32_s1(byte_index: u32) -> f32 {
    let value = i32(read_u8_s1(byte_index));
    return f32((value ^ 128) - 128);
}

fn f16_to_f32_s1(h: u32) -> f32 {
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

fn nibbles_low_s1(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(word & 15u),
        f32((word >> 8u) & 15u),
        f32((word >> 16u) & 15u),
        f32((word >> 24u) & 15u),
    );
}

fn nibbles_high_s1(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((word >> 4u) & 15u),
        f32((word >> 12u) & 15u),
        f32((word >> 20u) & 15u),
        f32((word >> 28u) & 15u),
    );
}

fn signed_bytes_s1(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((i32(word & 0xffu) ^ 128) - 128),
        f32((i32((word >> 8u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 16u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 24u) & 0xffu) ^ 128) - 128),
    );
}

fn scale_min_s1(scales_base: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let scale = read_u8_s1(scales_base + j) & 63u;
        let min = read_u8_s1(scales_base + j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = read_u8_s1(scales_base + j + 4u);
    let sjm4 = read_u8_s1(scales_base + j - 4u);
    let sj = read_u8_s1(scales_base + j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn chunk_q8_multi_s1(offset: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    let d = f16_to_f32_s1(read_u16_le_s1(offset));
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = read_u32_le_s1(offset + 2u + k * 4u);
        let q = signed_bytes_s1(word);
        acc = vec4<f32>(
            acc.x + dot(q, input[x0 + k]),
            acc.y + dot(q, input[x1 + k]),
            acc.z + dot(q, input[x2 + k]),
            acc.w + dot(q, input[x3 + k]),
        );
    }
    return acc * d;
}

fn chunk_q4_0_multi_s1(offset: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    let d = f16_to_f32_s1(read_u16_le_s1(offset));
    let bias = vec4<f32>(8.0);
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let word = read_u32_le_s1(offset + 2u + k * 4u);
        let low = nibbles_low_s1(word) - bias;
        let high = nibbles_high_s1(word) - bias;
        acc = vec4<f32>(
            acc.x + dot(low, input[x0 + k]) + dot(high, input[x0 + 4u + k]),
            acc.y + dot(low, input[x1 + k]) + dot(high, input[x1 + 4u + k]),
            acc.z + dot(low, input[x2 + k]) + dot(high, input[x2 + 4u + k]),
            acc.w + dot(low, input[x3 + k]) + dot(high, input[x3 + 4u + k]),
        );
    }
    return acc * d;
}


// Escala/minimo Q4_K extraidos dos registradores do cabecalho (slot 1).
fn scale_byte_regs_s1(y: u32, z: u32, w: u32, j: u32) -> u32 {
    var word = w;
    var shift = (j - 8u) * 8u;
    if (j < 4u) {
        word = y;
        shift = j * 8u;
    } else if (j < 8u) {
        word = z;
        shift = (j - 4u) * 8u;
    }
    return (word >> shift) & 0xffu;
}

fn scale_min_regs_s1(y: u32, z: u32, w: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let scale = scale_byte_regs_s1(y, z, w, j) & 63u;
        let min = scale_byte_regs_s1(y, z, w, j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = scale_byte_regs_s1(y, z, w, j + 4u);
    let sjm4 = scale_byte_regs_s1(y, z, w, j - 4u);
    let sj = scale_byte_regs_s1(y, z, w, j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn unaligned_s1(prev: u32, next: u32, shift: u32, hi_mask: u32) -> u32 {
    return (prev >> shift) | ((next << 16u) & hi_mask);
}

fn chunk_q4_k_multi_s1(
    offset: u32,
    sub: u32,
    x0: u32,
    x1: u32,
    x2: u32,
    x3: u32,
) -> vec4<f32> {
    let header = offset >> 2u;
    let d = f16_to_f32_s1(w1[header] & 0xffffu);
    let dmin = f16_to_f32_s1(w1[header] >> 16u);
    let group = sub >> 1u;
    let high = sub & 1u;
    let sc = scale_min_regs_s1(w1[header + 1u], w1[header + 2u], w1[header + 3u], group * 2u + high);
    let qs_base = (offset + 16u + group * 32u) >> 2u;
    var acc = vec4<f32>(0.0);
    var sum_x = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = w1[qs_base + k];
        var q: vec4<f32>;
        if (high == 0u) {
            q = nibbles_low_s1(word);
        } else {
            q = nibbles_high_s1(word);
        }
        let y0 = input[x0 + k];
        let y1 = input[x1 + k];
        let y2 = input[x2 + k];
        let y3 = input[x3 + k];
        acc = vec4<f32>(
            acc.x + dot(q, y0),
            acc.y + dot(q, y1),
            acc.z + dot(q, y2),
            acc.w + dot(q, y3),
        );
        sum_x = vec4<f32>(
            sum_x.x + y0.x + y0.y + y0.z + y0.w,
            sum_x.y + y1.x + y1.y + y1.z + y1.w,
            sum_x.z + y2.x + y2.y + y2.z + y2.w,
            sum_x.w + y3.x + y3.y + y3.z + y3.w,
        );
    }
    let scale = d * sc.x;
    let min = dmin * sc.y;
    return acc * scale - sum_x * min;
}

fn q6_quarter_s1(ql_word: u32, qh_word: u32, byte: u32, nibble_shift: u32, qh_shift: u32) -> f32 {
    let ql = (ql_word >> (byte * 8u + nibble_shift)) & 15u;
    let qh = (qh_word >> (byte * 8u + qh_shift)) & 3u;
    return f32(i32(ql | (qh << 4u)) - 32);
}

fn chunk_q6_k_multi_s1(
    offset: u32,
    sub: u32,
    x0: u32,
    x1: u32,
    x2: u32,
    x3: u32,
) -> vec4<f32> {
    // Janela deslizante: cada palavra de ql/qh e lida uma vez e recombinada
    // em registradores, como no kernel dedicado de Q6_K de um token.
    let d = f16_to_f32_s1(read_u16_le_s1(offset + 208u));
    let half = sub >> 2u;
    let quartet = sub & 3u;
    let ql_byte = offset + half * 64u + (quartet & 1u) * 32u;
    let qh_byte = offset + 128u + half * 32u;
    let nibble_shift = (quartet >> 1u) * 4u;
    let qh_shift = quartet * 2u;
    let sc_base = offset + 192u + half * 8u + quartet * 2u;
    let sc0 = read_i8_as_f32_s1(sc_base);
    let sc1 = read_i8_as_f32_s1(sc_base + 1u);
    let shift = (ql_byte & 3u) * 8u;
    let hi_mask = select(0u, 0xffffffffu, shift != 0u);
    let ql0 = ql_byte >> 2u;
    let qh0 = qh_byte >> 2u;
    var acc = vec4<f32>(0.0);
    var pa = w1[ql0];
    var ph = w1[qh0];
    for (var k = 0u; k < 8u; k = k + 1u) {
        let na = w1[ql0 + k + 1u];
        let nh = w1[qh0 + k + 1u];
        let qa = unaligned_s1(pa, na, shift, hi_mask);
        let qh = unaligned_s1(ph, nh, shift, hi_mask);
        pa = na;
        ph = nh;
        let q = vec4<f32>(
            q6_quarter_s1(qa, qh, 0u, nibble_shift, qh_shift),
            q6_quarter_s1(qa, qh, 1u, nibble_shift, qh_shift),
            q6_quarter_s1(qa, qh, 2u, nibble_shift, qh_shift),
            q6_quarter_s1(qa, qh, 3u, nibble_shift, qh_shift),
        );
        var sc = sc0;
        if (k >= 4u) {
            sc = sc1;
        }
        acc = vec4<f32>(
            acc.x + dot(q, input[x0 + k]) * sc,
            acc.y + dot(q, input[x1 + k]) * sc,
            acc.z + dot(q, input[x2 + k]) * sc,
            acc.w + dot(q, input[x3 + k]) * sc,
        );
    }
    return acc * d;
}

fn read_u8_s2(byte_index: u32) -> u32 {
    let word = w2[byte_index >> 2u];
    return (word >> ((byte_index & 3u) * 8u)) & 0xffu;
}

fn read_u32_le_s2(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift == 0u) {
        return w2[word];
    }
    return (w2[word] >> shift) | (w2[word + 1u] << (32u - shift));
}

fn read_u16_le_s2(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift <= 16u) {
        return (w2[word] >> shift) & 0xffffu;
    }
    return ((w2[word] >> shift) | (w2[word + 1u] << (32u - shift))) & 0xffffu;
}

fn read_i8_as_f32_s2(byte_index: u32) -> f32 {
    let value = i32(read_u8_s2(byte_index));
    return f32((value ^ 128) - 128);
}

fn f16_to_f32_s2(h: u32) -> f32 {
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

fn nibbles_low_s2(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(word & 15u),
        f32((word >> 8u) & 15u),
        f32((word >> 16u) & 15u),
        f32((word >> 24u) & 15u),
    );
}

fn nibbles_high_s2(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((word >> 4u) & 15u),
        f32((word >> 12u) & 15u),
        f32((word >> 20u) & 15u),
        f32((word >> 28u) & 15u),
    );
}

fn signed_bytes_s2(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((i32(word & 0xffu) ^ 128) - 128),
        f32((i32((word >> 8u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 16u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 24u) & 0xffu) ^ 128) - 128),
    );
}

fn scale_min_s2(scales_base: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let scale = read_u8_s2(scales_base + j) & 63u;
        let min = read_u8_s2(scales_base + j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = read_u8_s2(scales_base + j + 4u);
    let sjm4 = read_u8_s2(scales_base + j - 4u);
    let sj = read_u8_s2(scales_base + j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn chunk_q8_multi_s2(offset: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    let d = f16_to_f32_s2(read_u16_le_s2(offset));
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = read_u32_le_s2(offset + 2u + k * 4u);
        let q = signed_bytes_s2(word);
        acc = vec4<f32>(
            acc.x + dot(q, input[x0 + k]),
            acc.y + dot(q, input[x1 + k]),
            acc.z + dot(q, input[x2 + k]),
            acc.w + dot(q, input[x3 + k]),
        );
    }
    return acc * d;
}

fn chunk_q4_0_multi_s2(offset: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    let d = f16_to_f32_s2(read_u16_le_s2(offset));
    let bias = vec4<f32>(8.0);
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let word = read_u32_le_s2(offset + 2u + k * 4u);
        let low = nibbles_low_s2(word) - bias;
        let high = nibbles_high_s2(word) - bias;
        acc = vec4<f32>(
            acc.x + dot(low, input[x0 + k]) + dot(high, input[x0 + 4u + k]),
            acc.y + dot(low, input[x1 + k]) + dot(high, input[x1 + 4u + k]),
            acc.z + dot(low, input[x2 + k]) + dot(high, input[x2 + 4u + k]),
            acc.w + dot(low, input[x3 + k]) + dot(high, input[x3 + 4u + k]),
        );
    }
    return acc * d;
}


// Escala/minimo Q4_K extraidos dos registradores do cabecalho (slot 2).
fn scale_byte_regs_s2(y: u32, z: u32, w: u32, j: u32) -> u32 {
    var word = w;
    var shift = (j - 8u) * 8u;
    if (j < 4u) {
        word = y;
        shift = j * 8u;
    } else if (j < 8u) {
        word = z;
        shift = (j - 4u) * 8u;
    }
    return (word >> shift) & 0xffu;
}

fn scale_min_regs_s2(y: u32, z: u32, w: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let scale = scale_byte_regs_s2(y, z, w, j) & 63u;
        let min = scale_byte_regs_s2(y, z, w, j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = scale_byte_regs_s2(y, z, w, j + 4u);
    let sjm4 = scale_byte_regs_s2(y, z, w, j - 4u);
    let sj = scale_byte_regs_s2(y, z, w, j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn unaligned_s2(prev: u32, next: u32, shift: u32, hi_mask: u32) -> u32 {
    return (prev >> shift) | ((next << 16u) & hi_mask);
}

fn chunk_q4_k_multi_s2(
    offset: u32,
    sub: u32,
    x0: u32,
    x1: u32,
    x2: u32,
    x3: u32,
) -> vec4<f32> {
    let header = offset >> 2u;
    let d = f16_to_f32_s2(w2[header] & 0xffffu);
    let dmin = f16_to_f32_s2(w2[header] >> 16u);
    let group = sub >> 1u;
    let high = sub & 1u;
    let sc = scale_min_regs_s2(w2[header + 1u], w2[header + 2u], w2[header + 3u], group * 2u + high);
    let qs_base = (offset + 16u + group * 32u) >> 2u;
    var acc = vec4<f32>(0.0);
    var sum_x = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = w2[qs_base + k];
        var q: vec4<f32>;
        if (high == 0u) {
            q = nibbles_low_s2(word);
        } else {
            q = nibbles_high_s2(word);
        }
        let y0 = input[x0 + k];
        let y1 = input[x1 + k];
        let y2 = input[x2 + k];
        let y3 = input[x3 + k];
        acc = vec4<f32>(
            acc.x + dot(q, y0),
            acc.y + dot(q, y1),
            acc.z + dot(q, y2),
            acc.w + dot(q, y3),
        );
        sum_x = vec4<f32>(
            sum_x.x + y0.x + y0.y + y0.z + y0.w,
            sum_x.y + y1.x + y1.y + y1.z + y1.w,
            sum_x.z + y2.x + y2.y + y2.z + y2.w,
            sum_x.w + y3.x + y3.y + y3.z + y3.w,
        );
    }
    let scale = d * sc.x;
    let min = dmin * sc.y;
    return acc * scale - sum_x * min;
}

fn q6_quarter_s2(ql_word: u32, qh_word: u32, byte: u32, nibble_shift: u32, qh_shift: u32) -> f32 {
    let ql = (ql_word >> (byte * 8u + nibble_shift)) & 15u;
    let qh = (qh_word >> (byte * 8u + qh_shift)) & 3u;
    return f32(i32(ql | (qh << 4u)) - 32);
}

fn chunk_q6_k_multi_s2(
    offset: u32,
    sub: u32,
    x0: u32,
    x1: u32,
    x2: u32,
    x3: u32,
) -> vec4<f32> {
    // Janela deslizante: cada palavra de ql/qh e lida uma vez e recombinada
    // em registradores, como no kernel dedicado de Q6_K de um token.
    let d = f16_to_f32_s2(read_u16_le_s2(offset + 208u));
    let half = sub >> 2u;
    let quartet = sub & 3u;
    let ql_byte = offset + half * 64u + (quartet & 1u) * 32u;
    let qh_byte = offset + 128u + half * 32u;
    let nibble_shift = (quartet >> 1u) * 4u;
    let qh_shift = quartet * 2u;
    let sc_base = offset + 192u + half * 8u + quartet * 2u;
    let sc0 = read_i8_as_f32_s2(sc_base);
    let sc1 = read_i8_as_f32_s2(sc_base + 1u);
    let shift = (ql_byte & 3u) * 8u;
    let hi_mask = select(0u, 0xffffffffu, shift != 0u);
    let ql0 = ql_byte >> 2u;
    let qh0 = qh_byte >> 2u;
    var acc = vec4<f32>(0.0);
    var pa = w2[ql0];
    var ph = w2[qh0];
    for (var k = 0u; k < 8u; k = k + 1u) {
        let na = w2[ql0 + k + 1u];
        let nh = w2[qh0 + k + 1u];
        let qa = unaligned_s2(pa, na, shift, hi_mask);
        let qh = unaligned_s2(ph, nh, shift, hi_mask);
        pa = na;
        ph = nh;
        let q = vec4<f32>(
            q6_quarter_s2(qa, qh, 0u, nibble_shift, qh_shift),
            q6_quarter_s2(qa, qh, 1u, nibble_shift, qh_shift),
            q6_quarter_s2(qa, qh, 2u, nibble_shift, qh_shift),
            q6_quarter_s2(qa, qh, 3u, nibble_shift, qh_shift),
        );
        var sc = sc0;
        if (k >= 4u) {
            sc = sc1;
        }
        acc = vec4<f32>(
            acc.x + dot(q, input[x0 + k]) * sc,
            acc.y + dot(q, input[x1 + k]) * sc,
            acc.z + dot(q, input[x2 + k]) * sc,
            acc.w + dot(q, input[x3 + k]) * sc,
        );
    }
    return acc * d;
}


// Coluna (elemento) `c` (0..3) do vec4 `k` dentro do chunk: k*4+c.
fn chunk_col(k: u32, c: u32) -> u32 {
    return k * 4u + c;
}


// Chunk denso de 32 valores do slot 0 para os 4 tokens: offset em elementos.
fn chunk_dense_s0(offset: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let q = vec4<f32>(
            bitcast<f32>(w0[offset + chunk_col(k, 0u)]),
            bitcast<f32>(w0[offset + chunk_col(k, 1u)]),
            bitcast<f32>(w0[offset + chunk_col(k, 2u)]),
            bitcast<f32>(w0[offset + chunk_col(k, 3u)]),
        );
        acc = vec4<f32>(
            acc.x + dot(q, input[x0 + k]),
            acc.y + dot(q, input[x1 + k]),
            acc.z + dot(q, input[x2 + k]),
            acc.w + dot(q, input[x3 + k]),
        );
    }
    return acc;
}


// Despacha o chunk de 32 valores do slot 0 pelo dtype do produto.
fn chunk_s0(dtype: u32, row_offset: u32, chunk: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    let block = chunk >> 3u;
    let sub = chunk & 7u;
    if (dtype == 0u) {
        let offset = row_offset + chunk * 34u;
        return chunk_q8_multi_s0(offset, x0, x1, x2, x3);
    } else if (dtype == 1u) {
        let offset = row_offset + chunk * 18u;
        return chunk_q4_0_multi_s0(offset, x0, x1, x2, x3);
    } else if (dtype == 2u) {
        return chunk_q4_k_multi_s0(row_offset + block * 144u, sub, x0, x1, x2, x3);
    } else if (dtype == 3u) {
        return chunk_q6_k_multi_s0(row_offset + block * 210u, sub, x0, x1, x2, x3);
    }
    return chunk_dense_s0((row_offset >> 2u) + chunk * 32u, x0, x1, x2, x3);
}


// Chunk denso de 32 valores do slot 1 para os 4 tokens: offset em elementos.
fn chunk_dense_s1(offset: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let q = vec4<f32>(
            bitcast<f32>(w1[offset + chunk_col(k, 0u)]),
            bitcast<f32>(w1[offset + chunk_col(k, 1u)]),
            bitcast<f32>(w1[offset + chunk_col(k, 2u)]),
            bitcast<f32>(w1[offset + chunk_col(k, 3u)]),
        );
        acc = vec4<f32>(
            acc.x + dot(q, input[x0 + k]),
            acc.y + dot(q, input[x1 + k]),
            acc.z + dot(q, input[x2 + k]),
            acc.w + dot(q, input[x3 + k]),
        );
    }
    return acc;
}


// Despacha o chunk de 32 valores do slot 1 pelo dtype do produto.
fn chunk_s1(dtype: u32, row_offset: u32, chunk: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    let block = chunk >> 3u;
    let sub = chunk & 7u;
    if (dtype == 0u) {
        let offset = row_offset + chunk * 34u;
        return chunk_q8_multi_s1(offset, x0, x1, x2, x3);
    } else if (dtype == 1u) {
        let offset = row_offset + chunk * 18u;
        return chunk_q4_0_multi_s1(offset, x0, x1, x2, x3);
    } else if (dtype == 2u) {
        return chunk_q4_k_multi_s1(row_offset + block * 144u, sub, x0, x1, x2, x3);
    } else if (dtype == 3u) {
        return chunk_q6_k_multi_s1(row_offset + block * 210u, sub, x0, x1, x2, x3);
    }
    return chunk_dense_s1((row_offset >> 2u) + chunk * 32u, x0, x1, x2, x3);
}


// Chunk denso de 32 valores do slot 2 para os 4 tokens: offset em elementos.
fn chunk_dense_s2(offset: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let q = vec4<f32>(
            bitcast<f32>(w2[offset + chunk_col(k, 0u)]),
            bitcast<f32>(w2[offset + chunk_col(k, 1u)]),
            bitcast<f32>(w2[offset + chunk_col(k, 2u)]),
            bitcast<f32>(w2[offset + chunk_col(k, 3u)]),
        );
        acc = vec4<f32>(
            acc.x + dot(q, input[x0 + k]),
            acc.y + dot(q, input[x1 + k]),
            acc.z + dot(q, input[x2 + k]),
            acc.w + dot(q, input[x3 + k]),
        );
    }
    return acc;
}


// Despacha o chunk de 32 valores do slot 2 pelo dtype do produto.
fn chunk_s2(dtype: u32, row_offset: u32, chunk: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> vec4<f32> {
    let block = chunk >> 3u;
    let sub = chunk & 7u;
    if (dtype == 0u) {
        let offset = row_offset + chunk * 34u;
        return chunk_q8_multi_s2(offset, x0, x1, x2, x3);
    } else if (dtype == 1u) {
        let offset = row_offset + chunk * 18u;
        return chunk_q4_0_multi_s2(offset, x0, x1, x2, x3);
    } else if (dtype == 2u) {
        return chunk_q4_k_multi_s2(row_offset + block * 144u, sub, x0, x1, x2, x3);
    } else if (dtype == 3u) {
        return chunk_q6_k_multi_s2(row_offset + block * 210u, sub, x0, x1, x2, x3);
    }
    return chunk_dense_s2((row_offset >> 2u) + chunk * 32u, x0, x1, x2, x3);
}


var<workgroup> reduction: array<f32, 128>;

fn reduce4(sum: vec4<f32>, tid: u32) {
    reduction[tid] = sum.x;
    reduction[32u + tid] = sum.y;
    reduction[64u + tid] = sum.z;
    reduction[96u + tid] = sum.w;
    workgroupBarrier();
    var stride = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            reduction[tid] = reduction[tid] + reduction[tid + stride];
            reduction[32u + tid] = reduction[32u + tid] + reduction[32u + tid + stride];
            reduction[64u + tid] = reduction[64u + tid] + reduction[64u + tid + stride];
            reduction[96u + tid] = reduction[96u + tid] + reduction[96u + tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
}


// Somas parciais dos 4 tokens do grupo para a linha `row` do produto 0.
fn sums_s0(row: u32, bases: vec4<u32>, tid: u32) -> vec4<f32> {
    let cols = params.p[11];
    let row_offset = row * params.p[8];
    let chunks = cols / 32u;
    var sum = vec4<f32>(0.0);
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let step = chunk * 8u;
        sum = sum + chunk_s0(params.p[2], row_offset, chunk, bases.x + step, bases.y + step, bases.z + step, bases.w + step);
        chunk = chunk + 32u;
    }
    return sum;
}


// Somas parciais dos 4 tokens do grupo para a linha `row` do produto 1.
fn sums_s1(row: u32, bases: vec4<u32>, tid: u32) -> vec4<f32> {
    let cols = params.p[11];
    let row_offset = row * params.p[9];
    let chunks = cols / 32u;
    var sum = vec4<f32>(0.0);
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let step = chunk * 8u;
        sum = sum + chunk_s1(params.p[3], row_offset, chunk, bases.x + step, bases.y + step, bases.z + step, bases.w + step);
        chunk = chunk + 32u;
    }
    return sum;
}


// Somas parciais dos 4 tokens do grupo para a linha `row` do produto 2.
fn sums_s2(row: u32, bases: vec4<u32>, tid: u32) -> vec4<f32> {
    let cols = params.p[11];
    let row_offset = row * params.p[10];
    let chunks = cols / 32u;
    var sum = vec4<f32>(0.0);
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let step = chunk * 8u;
        sum = sum + chunk_s2(params.p[4], row_offset, chunk, bases.x + step, bases.y + step, bases.z + step, bases.w + step);
        chunk = chunk + 32u;
    }
    return sum;
}


@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let mode = params.p[1];
    let row = wid.x;
    let base = wid.y * 4u;
    let batch = params.p[12];
    let tid = lid.x;
    if (base >= batch) {
        return;
    }
    let rows0 = params.p[5];
    let t0 = base;
    let t1 = min(base + 1u, batch - 1u);
    let t2 = min(base + 2u, batch - 1u);
    let t3 = min(base + 3u, batch - 1u);
    let cols = params.p[11];
    let bases = vec4<u32>((t0 * cols) >> 2u, (t1 * cols) >> 2u, (t2 * cols) >> 2u, (t3 * cols) >> 2u);
    if (mode == 1u) {
        let gate_sum = sums_s0(row, bases, tid);
        reduce4(gate_sum, tid);
        var gate = vec4<f32>(0.0);
        if (tid == 0u) {
            gate = vec4<f32>(reduction[0], reduction[32], reduction[64], reduction[96]);
        }
        workgroupBarrier();
        let up_sum = sums_s1(row, bases, tid);
        reduce4(up_sum, tid);
        if (tid == 0u) {
            let up = vec4<f32>(reduction[0], reduction[32], reduction[64], reduction[96]);
            let silu0 = gate.x / (1.0 + exp(-gate.x));
            let silu1 = gate.y / (1.0 + exp(-gate.y));
            let silu2 = gate.z / (1.0 + exp(-gate.z));
            let silu3 = gate.w / (1.0 + exp(-gate.w));
            if (base < batch) {
                out0[base * rows0 + row] = silu0 * up.x;
            }
            if (base + 1u < batch) {
                out0[(base + 1u) * rows0 + row] = silu1 * up.y;
            }
            if (base + 2u < batch) {
                out0[(base + 2u) * rows0 + row] = silu2 * up.z;
            }
            if (base + 3u < batch) {
                out0[(base + 3u) * rows0 + row] = silu3 * up.w;
            }
        }
        return;
    }
    if (mode == 2u) {
        let sum = sums_s0(row, bases, tid);
        reduce4(sum, tid);
        if (tid == 0u) {
            if (base < batch) {
                let i = base * rows0 + row;
                out0[i] = reduction[0] + residual[i];
            }
            if (base + 1u < batch) {
                let i = (base + 1u) * rows0 + row;
                out0[i] = reduction[32] + residual[i];
            }
            if (base + 2u < batch) {
                let i = (base + 2u) * rows0 + row;
                out0[i] = reduction[64] + residual[i];
            }
            if (base + 3u < batch) {
                let i = (base + 3u) * rows0 + row;
                out0[i] = reduction[96] + residual[i];
            }
        }
        return;
    }
    if (wid.z == 0u || wid.z == 1u || wid.z == 2u) {
        var rows = rows0;
        if (wid.z == 1u) {
            rows = params.p[6];
        } else if (wid.z == 2u) {
            rows = params.p[7];
        }
        if (row >= rows) {
            return;
        }
        var sum = vec4<f32>(0.0);
        if (wid.z == 0u) {
            sum = sums_s0(row, bases, tid);
        } else if (wid.z == 1u) {
            sum = sums_s1(row, bases, tid);
        } else {
            sum = sums_s2(row, bases, tid);
        }
        reduce4(sum, tid);
        if (tid == 0u) {
            if (wid.z == 0u) {
                if (base < batch) { out0[base * rows + row] = reduction[0]; }
                if (base + 1u < batch) { out0[(base + 1u) * rows + row] = reduction[32]; }
                if (base + 2u < batch) { out0[(base + 2u) * rows + row] = reduction[64]; }
                if (base + 3u < batch) { out0[(base + 3u) * rows + row] = reduction[96]; }
            } else if (wid.z == 1u) {
                if (base < batch) { out1[base * rows + row] = reduction[0]; }
                if (base + 1u < batch) { out1[(base + 1u) * rows + row] = reduction[32]; }
                if (base + 2u < batch) { out1[(base + 2u) * rows + row] = reduction[64]; }
                if (base + 3u < batch) { out1[(base + 3u) * rows + row] = reduction[96]; }
            } else {
                if (base < batch) { out2[base * rows + row] = reduction[0]; }
                if (base + 1u < batch) { out2[(base + 1u) * rows + row] = reduction[32]; }
                if (base + 2u < batch) { out2[(base + 2u) * rows + row] = reduction[64]; }
                if (base + 3u < batch) { out2[(base + 3u) * rows + row] = reduction[96]; }
            }
        }
    }
}
