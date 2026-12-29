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

// Lê 4 bytes little-endian a partir de um índice de byte possivelmente
// desalinhado. Contratos dos chamadores: os 4 bytes pertencem a um bloco
// válido e o buffer tem padding até o próximo múltiplo de 4, então
// `word + 1` existe sempre que a leitura cruza palavras.
fn read_u32_le_s0(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift == 0u) {
        return w0[word];
    }
    return (w0[word] >> shift) | (w0[word + 1u] << (32u - shift));
}

// Lê 2 bytes little-endian de um cabeçalho F16 dentro do buffer.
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

// Converte um padrão binary16 (bits em u32) para f32, incluindo subnormais,
// infinito e NaN, sem depender da extensão shader-f16.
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

// Extrai escala e mínimo de 6 bits do índice `j` (0..8) do bloco Q4_K.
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

fn chunk_q8_s0(offset: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s0(read_u16_le_s0(offset));
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = read_u32_le_s0(offset + 2u + k * 4u);
        acc = acc + dot(signed_bytes_s0(word), input[x4 + k]);
    }
    return acc * d;
}

fn chunk_q4_0_s0(offset: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s0(read_u16_le_s0(offset));
    let bias = vec4<f32>(8.0);
    var acc = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let word = read_u32_le_s0(offset + 2u + k * 4u);
        let low = nibbles_low_s0(word) - bias;
        let high = nibbles_high_s0(word) - bias;
        acc = acc + dot(low, input[x4 + k]) + dot(high, input[x4 + 4u + k]);
    }
    return acc * d;
}

fn chunk_q4_k_s0(offset: u32, sub: u32, x4: u32) -> f32 {
    // Leitura por palavra: blocos Q4_K tem 144 bytes e qs_base e multiplo
    // de 4, entao nao ha deslocamento a recompor (como no kernel multi).
    let header = offset >> 2u;
    let d = f16_to_f32_s0(w0[header] & 0xffffu);
    let dmin = f16_to_f32_s0(w0[header] >> 16u);
    let group = sub >> 1u;
    let high = sub & 1u;
    let sc = scale_min_s0(offset + 4u, group * 2u + high);
    let qs_base = (offset + 16u + group * 32u) >> 2u;
    var acc = 0.0;
    var sum_x = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = w0[qs_base + k];
        var q: vec4<f32>;
        if (high == 0u) {
            q = nibbles_low_s0(word);
        } else {
            q = nibbles_high_s0(word);
        }
        let xv = input[x4 + k];
        acc = acc + dot(q, xv);
        sum_x = sum_x + xv.x + xv.y + xv.z + xv.w;
    }
    return acc * (d * sc.x) - sum_x * (dmin * sc.y);
}

fn q6_quarter_s0(ql_word: u32, qh_word: u32, byte: u32, nibble_shift: u32, qh_shift: u32) -> f32 {
    let ql = (ql_word >> (byte * 8u + nibble_shift)) & 15u;
    let qh = (qh_word >> (byte * 8u + qh_shift)) & 3u;
    return f32(i32(ql | (qh << 4u)) - 32);
}

fn chunk_q6_k_s0(offset: u32, sub: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s0(read_u16_le_s0(offset + 208u));
    let half = sub >> 2u;
    let quartet = sub & 3u;
    let ql_base = offset + half * 64u + (quartet & 1u) * 32u;
    let qh_base = offset + 128u + half * 32u;
    let nibble_shift = (quartet >> 1u) * 4u;
    let qh_shift = quartet * 2u;
    let sc_base = offset + 192u + half * 8u + quartet * 2u;
    let sc0 = read_i8_as_f32_s0(sc_base);
    let sc1 = read_i8_as_f32_s0(sc_base + 1u);
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let ql_word = read_u32_le_s0(ql_base + k * 4u);
        let qh_word = read_u32_le_s0(qh_base + k * 4u);
        let q = vec4<f32>(
            q6_quarter_s0(ql_word, qh_word, 0u, nibble_shift, qh_shift),
            q6_quarter_s0(ql_word, qh_word, 1u, nibble_shift, qh_shift),
            q6_quarter_s0(ql_word, qh_word, 2u, nibble_shift, qh_shift),
            q6_quarter_s0(ql_word, qh_word, 3u, nibble_shift, qh_shift),
        );
        var sc = sc0;
        if (k >= 4u) {
            sc = sc1;
        }
        acc = acc + dot(q, input[x4 + k]) * sc;
    }
    return acc * d;
}

fn block_reduce_s0(value: f32, tid: u32) -> f32 {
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

fn read_u8_s1(byte_index: u32) -> u32 {
    let word = w1[byte_index >> 2u];
    return (word >> ((byte_index & 3u) * 8u)) & 0xffu;
}

// Lê 4 bytes little-endian a partir de um índice de byte possivelmente
// desalinhado. Contratos dos chamadores: os 4 bytes pertencem a um bloco
// válido e o buffer tem padding até o próximo múltiplo de 4, então
// `word + 1` existe sempre que a leitura cruza palavras.
fn read_u32_le_s1(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift == 0u) {
        return w1[word];
    }
    return (w1[word] >> shift) | (w1[word + 1u] << (32u - shift));
}

// Lê 2 bytes little-endian de um cabeçalho F16 dentro do buffer.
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

// Converte um padrão binary16 (bits em u32) para f32, incluindo subnormais,
// infinito e NaN, sem depender da extensão shader-f16.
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

// Extrai escala e mínimo de 6 bits do índice `j` (0..8) do bloco Q4_K.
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

fn chunk_q8_s1(offset: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s1(read_u16_le_s1(offset));
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = read_u32_le_s1(offset + 2u + k * 4u);
        acc = acc + dot(signed_bytes_s1(word), input[x4 + k]);
    }
    return acc * d;
}

fn chunk_q4_0_s1(offset: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s1(read_u16_le_s1(offset));
    let bias = vec4<f32>(8.0);
    var acc = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let word = read_u32_le_s1(offset + 2u + k * 4u);
        let low = nibbles_low_s1(word) - bias;
        let high = nibbles_high_s1(word) - bias;
        acc = acc + dot(low, input[x4 + k]) + dot(high, input[x4 + 4u + k]);
    }
    return acc * d;
}

fn chunk_q4_k_s1(offset: u32, sub: u32, x4: u32) -> f32 {
    // Leitura por palavra: blocos Q4_K tem 144 bytes e qs_base e multiplo
    // de 4, entao nao ha deslocamento a recompor (como no kernel multi).
    let header = offset >> 2u;
    let d = f16_to_f32_s1(w1[header] & 0xffffu);
    let dmin = f16_to_f32_s1(w1[header] >> 16u);
    let group = sub >> 1u;
    let high = sub & 1u;
    let sc = scale_min_s1(offset + 4u, group * 2u + high);
    let qs_base = (offset + 16u + group * 32u) >> 2u;
    var acc = 0.0;
    var sum_x = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = w1[qs_base + k];
        var q: vec4<f32>;
        if (high == 0u) {
            q = nibbles_low_s1(word);
        } else {
            q = nibbles_high_s1(word);
        }
        let xv = input[x4 + k];
        acc = acc + dot(q, xv);
        sum_x = sum_x + xv.x + xv.y + xv.z + xv.w;
    }
    return acc * (d * sc.x) - sum_x * (dmin * sc.y);
}

fn q6_quarter_s1(ql_word: u32, qh_word: u32, byte: u32, nibble_shift: u32, qh_shift: u32) -> f32 {
    let ql = (ql_word >> (byte * 8u + nibble_shift)) & 15u;
    let qh = (qh_word >> (byte * 8u + qh_shift)) & 3u;
    return f32(i32(ql | (qh << 4u)) - 32);
}

fn chunk_q6_k_s1(offset: u32, sub: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s1(read_u16_le_s1(offset + 208u));
    let half = sub >> 2u;
    let quartet = sub & 3u;
    let ql_base = offset + half * 64u + (quartet & 1u) * 32u;
    let qh_base = offset + 128u + half * 32u;
    let nibble_shift = (quartet >> 1u) * 4u;
    let qh_shift = quartet * 2u;
    let sc_base = offset + 192u + half * 8u + quartet * 2u;
    let sc0 = read_i8_as_f32_s1(sc_base);
    let sc1 = read_i8_as_f32_s1(sc_base + 1u);
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let ql_word = read_u32_le_s1(ql_base + k * 4u);
        let qh_word = read_u32_le_s1(qh_base + k * 4u);
        let q = vec4<f32>(
            q6_quarter_s1(ql_word, qh_word, 0u, nibble_shift, qh_shift),
            q6_quarter_s1(ql_word, qh_word, 1u, nibble_shift, qh_shift),
            q6_quarter_s1(ql_word, qh_word, 2u, nibble_shift, qh_shift),
            q6_quarter_s1(ql_word, qh_word, 3u, nibble_shift, qh_shift),
        );
        var sc = sc0;
        if (k >= 4u) {
            sc = sc1;
        }
        acc = acc + dot(q, input[x4 + k]) * sc;
    }
    return acc * d;
}

fn block_reduce_s1(value: f32, tid: u32) -> f32 {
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

fn read_u8_s2(byte_index: u32) -> u32 {
    let word = w2[byte_index >> 2u];
    return (word >> ((byte_index & 3u) * 8u)) & 0xffu;
}

// Lê 4 bytes little-endian a partir de um índice de byte possivelmente
// desalinhado. Contratos dos chamadores: os 4 bytes pertencem a um bloco
// válido e o buffer tem padding até o próximo múltiplo de 4, então
// `word + 1` existe sempre que a leitura cruza palavras.
fn read_u32_le_s2(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift == 0u) {
        return w2[word];
    }
    return (w2[word] >> shift) | (w2[word + 1u] << (32u - shift));
}

// Lê 2 bytes little-endian de um cabeçalho F16 dentro do buffer.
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

// Converte um padrão binary16 (bits em u32) para f32, incluindo subnormais,
// infinito e NaN, sem depender da extensão shader-f16.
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

// Extrai escala e mínimo de 6 bits do índice `j` (0..8) do bloco Q4_K.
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

fn chunk_q8_s2(offset: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s2(read_u16_le_s2(offset));
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = read_u32_le_s2(offset + 2u + k * 4u);
        acc = acc + dot(signed_bytes_s2(word), input[x4 + k]);
    }
    return acc * d;
}

fn chunk_q4_0_s2(offset: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s2(read_u16_le_s2(offset));
    let bias = vec4<f32>(8.0);
    var acc = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let word = read_u32_le_s2(offset + 2u + k * 4u);
        let low = nibbles_low_s2(word) - bias;
        let high = nibbles_high_s2(word) - bias;
        acc = acc + dot(low, input[x4 + k]) + dot(high, input[x4 + 4u + k]);
    }
    return acc * d;
}

fn chunk_q4_k_s2(offset: u32, sub: u32, x4: u32) -> f32 {
    // Leitura por palavra: blocos Q4_K tem 144 bytes e qs_base e multiplo
    // de 4, entao nao ha deslocamento a recompor (como no kernel multi).
    let header = offset >> 2u;
    let d = f16_to_f32_s2(w2[header] & 0xffffu);
    let dmin = f16_to_f32_s2(w2[header] >> 16u);
    let group = sub >> 1u;
    let high = sub & 1u;
    let sc = scale_min_s2(offset + 4u, group * 2u + high);
    let qs_base = (offset + 16u + group * 32u) >> 2u;
    var acc = 0.0;
    var sum_x = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = w2[qs_base + k];
        var q: vec4<f32>;
        if (high == 0u) {
            q = nibbles_low_s2(word);
        } else {
            q = nibbles_high_s2(word);
        }
        let xv = input[x4 + k];
        acc = acc + dot(q, xv);
        sum_x = sum_x + xv.x + xv.y + xv.z + xv.w;
    }
    return acc * (d * sc.x) - sum_x * (dmin * sc.y);
}

fn q6_quarter_s2(ql_word: u32, qh_word: u32, byte: u32, nibble_shift: u32, qh_shift: u32) -> f32 {
    let ql = (ql_word >> (byte * 8u + nibble_shift)) & 15u;
    let qh = (qh_word >> (byte * 8u + qh_shift)) & 3u;
    return f32(i32(ql | (qh << 4u)) - 32);
}

fn chunk_q6_k_s2(offset: u32, sub: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s2(read_u16_le_s2(offset + 208u));
    let half = sub >> 2u;
    let quartet = sub & 3u;
    let ql_base = offset + half * 64u + (quartet & 1u) * 32u;
    let qh_base = offset + 128u + half * 32u;
    let nibble_shift = (quartet >> 1u) * 4u;
    let qh_shift = quartet * 2u;
    let sc_base = offset + 192u + half * 8u + quartet * 2u;
    let sc0 = read_i8_as_f32_s2(sc_base);
    let sc1 = read_i8_as_f32_s2(sc_base + 1u);
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let ql_word = read_u32_le_s2(ql_base + k * 4u);
        let qh_word = read_u32_le_s2(qh_base + k * 4u);
        let q = vec4<f32>(
            q6_quarter_s2(ql_word, qh_word, 0u, nibble_shift, qh_shift),
            q6_quarter_s2(ql_word, qh_word, 1u, nibble_shift, qh_shift),
            q6_quarter_s2(ql_word, qh_word, 2u, nibble_shift, qh_shift),
            q6_quarter_s2(ql_word, qh_word, 3u, nibble_shift, qh_shift),
        );
        var sc = sc0;
        if (k >= 4u) {
            sc = sc1;
        }
        acc = acc + dot(q, input[x4 + k]) * sc;
    }
    return acc * d;
}

fn block_reduce_s2(value: f32, tid: u32) -> f32 {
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


// Coluna (elemento) `c` (0..3) do vec4 `k` dentro do chunk: k*4+c.
fn chunk_col(k: u32, c: u32) -> u32 {
    return k * 4u + c;
}


// Chunk denso de 32 valores do slot 0: offset em elementos (linha*cols).
fn chunk_dense_s0(offset: u32, x4: u32) -> f32 {
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let q = vec4<f32>(
            bitcast<f32>(w0[offset + chunk_col(k, 0u)]),
            bitcast<f32>(w0[offset + chunk_col(k, 1u)]),
            bitcast<f32>(w0[offset + chunk_col(k, 2u)]),
            bitcast<f32>(w0[offset + chunk_col(k, 3u)]),
        );
        acc = acc + dot(q, input[x4 + k]);
    }
    return acc;
}


// Despacha o chunk de 32 valores do slot 0 pelo dtype do produto.
fn chunk_s0(dtype: u32, row_offset: u32, chunk: u32, x4: u32) -> f32 {
    let block = chunk >> 3u;
    let sub = chunk & 7u;
    if (dtype == 0u) {
        let offset = row_offset + chunk * 34u;
        return chunk_q8_s0(offset, x4);
    } else if (dtype == 1u) {
        let offset = row_offset + chunk * 18u;
        return chunk_q4_0_s0(offset, x4);
    } else if (dtype == 2u) {
        return chunk_q4_k_s0(row_offset + block * 144u, sub, x4);
    } else if (dtype == 3u) {
        return chunk_q6_k_s0(row_offset + block * 210u, sub, x4);
    }
    return chunk_dense_s0((row_offset >> 2u) + chunk * 32u, x4);
}


// Chunk denso de 32 valores do slot 1: offset em elementos (linha*cols).
fn chunk_dense_s1(offset: u32, x4: u32) -> f32 {
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let q = vec4<f32>(
            bitcast<f32>(w1[offset + chunk_col(k, 0u)]),
            bitcast<f32>(w1[offset + chunk_col(k, 1u)]),
            bitcast<f32>(w1[offset + chunk_col(k, 2u)]),
            bitcast<f32>(w1[offset + chunk_col(k, 3u)]),
        );
        acc = acc + dot(q, input[x4 + k]);
    }
    return acc;
}


// Despacha o chunk de 32 valores do slot 1 pelo dtype do produto.
fn chunk_s1(dtype: u32, row_offset: u32, chunk: u32, x4: u32) -> f32 {
    let block = chunk >> 3u;
    let sub = chunk & 7u;
    if (dtype == 0u) {
        let offset = row_offset + chunk * 34u;
        return chunk_q8_s1(offset, x4);
    } else if (dtype == 1u) {
        let offset = row_offset + chunk * 18u;
        return chunk_q4_0_s1(offset, x4);
    } else if (dtype == 2u) {
        return chunk_q4_k_s1(row_offset + block * 144u, sub, x4);
    } else if (dtype == 3u) {
        return chunk_q6_k_s1(row_offset + block * 210u, sub, x4);
    }
    return chunk_dense_s1((row_offset >> 2u) + chunk * 32u, x4);
}


// Chunk denso de 32 valores do slot 2: offset em elementos (linha*cols).
fn chunk_dense_s2(offset: u32, x4: u32) -> f32 {
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let q = vec4<f32>(
            bitcast<f32>(w2[offset + chunk_col(k, 0u)]),
            bitcast<f32>(w2[offset + chunk_col(k, 1u)]),
            bitcast<f32>(w2[offset + chunk_col(k, 2u)]),
            bitcast<f32>(w2[offset + chunk_col(k, 3u)]),
        );
        acc = acc + dot(q, input[x4 + k]);
    }
    return acc;
}


// Despacha o chunk de 32 valores do slot 2 pelo dtype do produto.
fn chunk_s2(dtype: u32, row_offset: u32, chunk: u32, x4: u32) -> f32 {
    let block = chunk >> 3u;
    let sub = chunk & 7u;
    if (dtype == 0u) {
        let offset = row_offset + chunk * 34u;
        return chunk_q8_s2(offset, x4);
    } else if (dtype == 1u) {
        let offset = row_offset + chunk * 18u;
        return chunk_q4_0_s2(offset, x4);
    } else if (dtype == 2u) {
        return chunk_q4_k_s2(row_offset + block * 144u, sub, x4);
    } else if (dtype == 3u) {
        return chunk_q6_k_s2(row_offset + block * 210u, sub, x4);
    }
    return chunk_dense_s2((row_offset >> 2u) + chunk * 32u, x4);
}


var<workgroup> reduction: array<f32, 64>;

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


// --- Caminhos especializados de um token (slot 0) ---
// Escala/minimo Q4_K extraidos dos registradores do cabecalho, sem releituras
// byte a byte; grupos de 64 valores como no kernel dedicado de Q4_K.
fn scale_byte_s0(y: u32, z: u32, w: u32, j: u32) -> u32 {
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
        let scale = scale_byte_s0(y, z, w, j) & 63u;
        let min = scale_byte_s0(y, z, w, j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = scale_byte_s0(y, z, w, j + 4u);
    let sjm4 = scale_byte_s0(y, z, w, j - 4u);
    let sj = scale_byte_s0(y, z, w, j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn pair_contrib_s0(word: u32, xl: vec4<f32>, xh: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        dot(nibbles_low_s0(word), xl),
        xl.x + xl.y + xl.z + xl.w,
        dot(nibbles_high_s0(word), xh),
        xh.x + xh.y + xh.z + xh.w,
    );
}

fn group_q4_k_s0(head: vec4<u32>, qa: vec4<u32>, qb: vec4<u32>, g: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s0(head.x & 0xffffu);
    let dmin = f16_to_f32_s0(head.x >> 16u);
    let sc_even = scale_min_regs_s0(head.y, head.z, head.w, g * 2u);
    let sc_odd = scale_min_regs_s0(head.y, head.z, head.w, g * 2u + 1u);
    var t = pair_contrib_s0(qa.x, input[x4 + 0u], input[x4 + 8u]);
    t = t + pair_contrib_s0(qa.y, input[x4 + 1u], input[x4 + 9u]);
    t = t + pair_contrib_s0(qa.z, input[x4 + 2u], input[x4 + 10u]);
    t = t + pair_contrib_s0(qa.w, input[x4 + 3u], input[x4 + 11u]);
    t = t + pair_contrib_s0(qb.x, input[x4 + 4u], input[x4 + 12u]);
    t = t + pair_contrib_s0(qb.y, input[x4 + 5u], input[x4 + 13u]);
    t = t + pair_contrib_s0(qb.z, input[x4 + 6u], input[x4 + 14u]);
    t = t + pair_contrib_s0(qb.w, input[x4 + 7u], input[x4 + 15u]);
    return t.x * (d * sc_even.x) - t.y * (dmin * sc_even.y)
        + t.z * (d * sc_odd.x) - t.w * (dmin * sc_odd.y);
}

fn sum_q4k_s0(row: u32, tid: u32) -> f32 {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let row_bytes = params.p[8];
    let word_base = (row * row_bytes) >> 2u;
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let g = chunk & 3u;
        let hb = word_base + block * 36u;
        let head = vec4<u32>(w0[hb], w0[hb + 1u], w0[hb + 2u], w0[hb + 3u]);
        let qb0 = hb + 4u + g * 8u;
        let qa = vec4<u32>(w0[qb0], w0[qb0 + 1u], w0[qb0 + 2u], w0[qb0 + 3u]);
        let qb = vec4<u32>(w0[qb0 + 4u], w0[qb0 + 5u], w0[qb0 + 6u], w0[qb0 + 7u]);
        sum = sum + group_q4_k_s0(head, qa, qb, g, chunk * 16u);
        chunk = chunk + 32u;
    }
    return sum;
}

fn i8_to_f32_s0(bits: u32) -> f32 {
    let value = i32(bits & 0xffu);
    return f32((value ^ 128) - 128);
}

fn q6_vec_s0(ql: u32, qh: u32, nibble_shift: u32, qh_shift: u32) -> vec4<f32> {
    return vec4<f32>(
        q6_quarter_s0(ql, qh, 0u, nibble_shift, qh_shift),
        q6_quarter_s0(ql, qh, 1u, nibble_shift, qh_shift),
        q6_quarter_s0(ql, qh, 2u, nibble_shift, qh_shift),
        q6_quarter_s0(ql, qh, 3u, nibble_shift, qh_shift),
    );
}

fn unaligned_s0(prev: u32, next: u32, shift: u32, hi_mask: u32) -> u32 {
    return (prev >> shift) | ((next << 16u) & hi_mask);
}

fn pair_q6_k_s0(offset: u32, half: u32, pair: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s0(read_u16_le_s0(offset + 208u));
    let shift = (offset & 3u) * 8u;
    let hi_mask = select(0u, 0xffffffffu, shift != 0u);
    let qa0 = (offset + half * 64u) >> 2u;
    let qb0 = qa0 + 8u;
    let qh0 = (offset + 128u + half * 32u) >> 2u;
    let sc0 = (offset + 192u + half * 8u + pair * 4u) >> 2u;
    let nibble_shift = pair * 4u;
    let qh_shift_a = pair * 4u;
    let qh_shift_b = pair * 4u + 2u;
    let sc_word = unaligned_s0(w0[sc0], w0[sc0 + 1u], shift, hi_mask);
    let sa_lo = i8_to_f32_s0(sc_word);
    let sa_hi = i8_to_f32_s0(sc_word >> 8u);
    let sb_lo = i8_to_f32_s0(sc_word >> 16u);
    let sb_hi = i8_to_f32_s0(sc_word >> 24u);
    var acc_a = 0.0;
    var acc_b = 0.0;
    var pa = w0[qa0];
    var pb = w0[qb0];
    var ph = w0[qh0];
    for (var k = 0u; k < 8u; k = k + 1u) {
        let na = w0[qa0 + k + 1u];
        let nb = w0[qb0 + k + 1u];
        let nh = w0[qh0 + k + 1u];
        let qa = unaligned_s0(pa, na, shift, hi_mask);
        let qb = unaligned_s0(pb, nb, shift, hi_mask);
        let qh = unaligned_s0(ph, nh, shift, hi_mask);
        pa = na;
        pb = nb;
        ph = nh;
        let high = k >= 4u;
        let sa = select(sa_lo, sa_hi, high);
        let sb = select(sb_lo, sb_hi, high);
        acc_a = acc_a + dot(q6_vec_s0(qa, qh, nibble_shift, qh_shift_a), input[x4 + k]) * sa;
        acc_b = acc_b + dot(q6_vec_s0(qb, qh, nibble_shift, qh_shift_b), input[x4 + 8u + k]) * sb;
    }
    return (acc_a + acc_b) * d;
}

fn sum_q6k_s0(row: u32, tid: u32) -> f32 {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let row_offset = row * params.p[8];
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let in_block = chunk & 3u;
        sum = sum + pair_q6_k_s0(row_offset + block * 210u, in_block >> 1u, in_block & 1u, chunk * 16u);
        chunk = chunk + 32u;
    }
    return sum;
}


// Caminho dual Q4_K do slot 0: um workgroup calcula duas linhas do produto,
// reutilizando as leituras da entrada entre elas (como no kernel dedicado).
fn reduce_dual_s0(tid: u32) -> vec2<f32> {
    workgroupBarrier();
    if (tid < 16u) {
        reduction[tid] = reduction[tid] + reduction[tid + 16u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[48u + tid];
    }
    workgroupBarrier();
    if (tid < 8u) {
        reduction[tid] = reduction[tid] + reduction[tid + 8u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[40u + tid];
    }
    workgroupBarrier();
    if (tid < 4u) {
        reduction[tid] = reduction[tid] + reduction[tid + 4u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[36u + tid];
    }
    workgroupBarrier();
    if (tid < 2u) {
        reduction[tid] = reduction[tid] + reduction[tid + 2u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[34u + tid];
    }
    workgroupBarrier();
    if (tid < 1u) {
        reduction[0u] = reduction[0u] + reduction[1u];
        reduction[32u] = reduction[32u] + reduction[33u];
    }
    return vec2<f32>(reduction[0u], reduction[32u]);
}

fn total_q4k_dual_s0(row_a: u32, has_b: bool, tid: u32) -> vec2<f32> {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let row_bytes = params.p[8];
    let base_a = (row_a * row_bytes) >> 2u;
    let base_b = ((row_a + 1u) * row_bytes) >> 2u;
    var sum_a = 0.0;
    var sum_b = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let g = chunk & 3u;
        let x4 = chunk * 16u;
        let hb_a = base_a + block * 36u;
        let head_a = vec4<u32>(w0[hb_a], w0[hb_a + 1u], w0[hb_a + 2u], w0[hb_a + 3u]);
        let qb_a0 = hb_a + 4u + g * 8u;
        let qa_a = vec4<u32>(w0[qb_a0], w0[qb_a0 + 1u], w0[qb_a0 + 2u], w0[qb_a0 + 3u]);
        let qb_a = vec4<u32>(w0[qb_a0 + 4u], w0[qb_a0 + 5u], w0[qb_a0 + 6u], w0[qb_a0 + 7u]);
        sum_a = sum_a + group_q4_k_s0(head_a, qa_a, qb_a, g, x4);
        if (has_b) {
            let hb_b = base_b + block * 36u;
            let head_b = vec4<u32>(w0[hb_b], w0[hb_b + 1u], w0[hb_b + 2u], w0[hb_b + 3u]);
            let qb_b0 = hb_b + 4u + g * 8u;
            let qa_b = vec4<u32>(w0[qb_b0], w0[qb_b0 + 1u], w0[qb_b0 + 2u], w0[qb_b0 + 3u]);
            let qb_b = vec4<u32>(w0[qb_b0 + 4u], w0[qb_b0 + 5u], w0[qb_b0 + 6u], w0[qb_b0 + 7u]);
            sum_b = sum_b + group_q4_k_s0(head_b, qa_b, qb_b, g, x4);
        }
        chunk = chunk + 32u;
    }
    reduction[tid] = sum_a;
    if (has_b) {
        reduction[32u + tid] = sum_b;
    } else {
        reduction[32u + tid] = 0.0;
    }
    return reduce_dual_s0(tid);
}

// Soma da linha `row` do produto 0 (token unico), ja reduzida.
fn total_s0(row: u32, tid: u32) -> f32 {
    let dtype = params.p[2];
    var sum = 0.0;
    if (dtype == 2u) {
        sum = sum_q4k_s0(row, tid);
    } else if (dtype == 3u) {
        sum = sum_q6k_s0(row, tid);
    } else {
        let cols = params.p[11];
        let chunks = cols / 32u;
        let row_offset = row * params.p[8];
        var chunk = tid;
        loop {
            if (chunk >= chunks) {
                break;
            }
            sum = sum + chunk_s0(dtype, row_offset, chunk, chunk * 8u);
            chunk = chunk + 32u;
        }
    }
    let total = block_reduce(sum, tid);
    workgroupBarrier();
    return total;
}



// --- Caminhos especializados de um token (slot 1) ---
// Escala/minimo Q4_K extraidos dos registradores do cabecalho, sem releituras
// byte a byte; grupos de 64 valores como no kernel dedicado de Q4_K.
fn scale_byte_s1(y: u32, z: u32, w: u32, j: u32) -> u32 {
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
        let scale = scale_byte_s1(y, z, w, j) & 63u;
        let min = scale_byte_s1(y, z, w, j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = scale_byte_s1(y, z, w, j + 4u);
    let sjm4 = scale_byte_s1(y, z, w, j - 4u);
    let sj = scale_byte_s1(y, z, w, j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn pair_contrib_s1(word: u32, xl: vec4<f32>, xh: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        dot(nibbles_low_s1(word), xl),
        xl.x + xl.y + xl.z + xl.w,
        dot(nibbles_high_s1(word), xh),
        xh.x + xh.y + xh.z + xh.w,
    );
}

fn group_q4_k_s1(head: vec4<u32>, qa: vec4<u32>, qb: vec4<u32>, g: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s1(head.x & 0xffffu);
    let dmin = f16_to_f32_s1(head.x >> 16u);
    let sc_even = scale_min_regs_s1(head.y, head.z, head.w, g * 2u);
    let sc_odd = scale_min_regs_s1(head.y, head.z, head.w, g * 2u + 1u);
    var t = pair_contrib_s1(qa.x, input[x4 + 0u], input[x4 + 8u]);
    t = t + pair_contrib_s1(qa.y, input[x4 + 1u], input[x4 + 9u]);
    t = t + pair_contrib_s1(qa.z, input[x4 + 2u], input[x4 + 10u]);
    t = t + pair_contrib_s1(qa.w, input[x4 + 3u], input[x4 + 11u]);
    t = t + pair_contrib_s1(qb.x, input[x4 + 4u], input[x4 + 12u]);
    t = t + pair_contrib_s1(qb.y, input[x4 + 5u], input[x4 + 13u]);
    t = t + pair_contrib_s1(qb.z, input[x4 + 6u], input[x4 + 14u]);
    t = t + pair_contrib_s1(qb.w, input[x4 + 7u], input[x4 + 15u]);
    return t.x * (d * sc_even.x) - t.y * (dmin * sc_even.y)
        + t.z * (d * sc_odd.x) - t.w * (dmin * sc_odd.y);
}

fn sum_q4k_s1(row: u32, tid: u32) -> f32 {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let row_bytes = params.p[9];
    let word_base = (row * row_bytes) >> 2u;
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let g = chunk & 3u;
        let hb = word_base + block * 36u;
        let head = vec4<u32>(w1[hb], w1[hb + 1u], w1[hb + 2u], w1[hb + 3u]);
        let qb0 = hb + 4u + g * 8u;
        let qa = vec4<u32>(w1[qb0], w1[qb0 + 1u], w1[qb0 + 2u], w1[qb0 + 3u]);
        let qb = vec4<u32>(w1[qb0 + 4u], w1[qb0 + 5u], w1[qb0 + 6u], w1[qb0 + 7u]);
        sum = sum + group_q4_k_s1(head, qa, qb, g, chunk * 16u);
        chunk = chunk + 32u;
    }
    return sum;
}

fn i8_to_f32_s1(bits: u32) -> f32 {
    let value = i32(bits & 0xffu);
    return f32((value ^ 128) - 128);
}

fn q6_vec_s1(ql: u32, qh: u32, nibble_shift: u32, qh_shift: u32) -> vec4<f32> {
    return vec4<f32>(
        q6_quarter_s1(ql, qh, 0u, nibble_shift, qh_shift),
        q6_quarter_s1(ql, qh, 1u, nibble_shift, qh_shift),
        q6_quarter_s1(ql, qh, 2u, nibble_shift, qh_shift),
        q6_quarter_s1(ql, qh, 3u, nibble_shift, qh_shift),
    );
}

fn unaligned_s1(prev: u32, next: u32, shift: u32, hi_mask: u32) -> u32 {
    return (prev >> shift) | ((next << 16u) & hi_mask);
}

fn pair_q6_k_s1(offset: u32, half: u32, pair: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s1(read_u16_le_s1(offset + 208u));
    let shift = (offset & 3u) * 8u;
    let hi_mask = select(0u, 0xffffffffu, shift != 0u);
    let qa0 = (offset + half * 64u) >> 2u;
    let qb0 = qa0 + 8u;
    let qh0 = (offset + 128u + half * 32u) >> 2u;
    let sc0 = (offset + 192u + half * 8u + pair * 4u) >> 2u;
    let nibble_shift = pair * 4u;
    let qh_shift_a = pair * 4u;
    let qh_shift_b = pair * 4u + 2u;
    let sc_word = unaligned_s1(w1[sc0], w1[sc0 + 1u], shift, hi_mask);
    let sa_lo = i8_to_f32_s1(sc_word);
    let sa_hi = i8_to_f32_s1(sc_word >> 8u);
    let sb_lo = i8_to_f32_s1(sc_word >> 16u);
    let sb_hi = i8_to_f32_s1(sc_word >> 24u);
    var acc_a = 0.0;
    var acc_b = 0.0;
    var pa = w1[qa0];
    var pb = w1[qb0];
    var ph = w1[qh0];
    for (var k = 0u; k < 8u; k = k + 1u) {
        let na = w1[qa0 + k + 1u];
        let nb = w1[qb0 + k + 1u];
        let nh = w1[qh0 + k + 1u];
        let qa = unaligned_s1(pa, na, shift, hi_mask);
        let qb = unaligned_s1(pb, nb, shift, hi_mask);
        let qh = unaligned_s1(ph, nh, shift, hi_mask);
        pa = na;
        pb = nb;
        ph = nh;
        let high = k >= 4u;
        let sa = select(sa_lo, sa_hi, high);
        let sb = select(sb_lo, sb_hi, high);
        acc_a = acc_a + dot(q6_vec_s1(qa, qh, nibble_shift, qh_shift_a), input[x4 + k]) * sa;
        acc_b = acc_b + dot(q6_vec_s1(qb, qh, nibble_shift, qh_shift_b), input[x4 + 8u + k]) * sb;
    }
    return (acc_a + acc_b) * d;
}

fn sum_q6k_s1(row: u32, tid: u32) -> f32 {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let row_offset = row * params.p[9];
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let in_block = chunk & 3u;
        sum = sum + pair_q6_k_s1(row_offset + block * 210u, in_block >> 1u, in_block & 1u, chunk * 16u);
        chunk = chunk + 32u;
    }
    return sum;
}


// Caminho dual Q4_K do slot 1: um workgroup calcula duas linhas do produto,
// reutilizando as leituras da entrada entre elas (como no kernel dedicado).
fn reduce_dual_s1(tid: u32) -> vec2<f32> {
    workgroupBarrier();
    if (tid < 16u) {
        reduction[tid] = reduction[tid] + reduction[tid + 16u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[48u + tid];
    }
    workgroupBarrier();
    if (tid < 8u) {
        reduction[tid] = reduction[tid] + reduction[tid + 8u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[40u + tid];
    }
    workgroupBarrier();
    if (tid < 4u) {
        reduction[tid] = reduction[tid] + reduction[tid + 4u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[36u + tid];
    }
    workgroupBarrier();
    if (tid < 2u) {
        reduction[tid] = reduction[tid] + reduction[tid + 2u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[34u + tid];
    }
    workgroupBarrier();
    if (tid < 1u) {
        reduction[0u] = reduction[0u] + reduction[1u];
        reduction[32u] = reduction[32u] + reduction[33u];
    }
    return vec2<f32>(reduction[0u], reduction[32u]);
}

fn total_q4k_dual_s1(row_a: u32, has_b: bool, tid: u32) -> vec2<f32> {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let row_bytes = params.p[9];
    let base_a = (row_a * row_bytes) >> 2u;
    let base_b = ((row_a + 1u) * row_bytes) >> 2u;
    var sum_a = 0.0;
    var sum_b = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let g = chunk & 3u;
        let x4 = chunk * 16u;
        let hb_a = base_a + block * 36u;
        let head_a = vec4<u32>(w1[hb_a], w1[hb_a + 1u], w1[hb_a + 2u], w1[hb_a + 3u]);
        let qb_a0 = hb_a + 4u + g * 8u;
        let qa_a = vec4<u32>(w1[qb_a0], w1[qb_a0 + 1u], w1[qb_a0 + 2u], w1[qb_a0 + 3u]);
        let qb_a = vec4<u32>(w1[qb_a0 + 4u], w1[qb_a0 + 5u], w1[qb_a0 + 6u], w1[qb_a0 + 7u]);
        sum_a = sum_a + group_q4_k_s1(head_a, qa_a, qb_a, g, x4);
        if (has_b) {
            let hb_b = base_b + block * 36u;
            let head_b = vec4<u32>(w1[hb_b], w1[hb_b + 1u], w1[hb_b + 2u], w1[hb_b + 3u]);
            let qb_b0 = hb_b + 4u + g * 8u;
            let qa_b = vec4<u32>(w1[qb_b0], w1[qb_b0 + 1u], w1[qb_b0 + 2u], w1[qb_b0 + 3u]);
            let qb_b = vec4<u32>(w1[qb_b0 + 4u], w1[qb_b0 + 5u], w1[qb_b0 + 6u], w1[qb_b0 + 7u]);
            sum_b = sum_b + group_q4_k_s1(head_b, qa_b, qb_b, g, x4);
        }
        chunk = chunk + 32u;
    }
    reduction[tid] = sum_a;
    if (has_b) {
        reduction[32u + tid] = sum_b;
    } else {
        reduction[32u + tid] = 0.0;
    }
    return reduce_dual_s1(tid);
}

// Soma da linha `row` do produto 1 (token unico), ja reduzida.
fn total_s1(row: u32, tid: u32) -> f32 {
    let dtype = params.p[3];
    var sum = 0.0;
    if (dtype == 2u) {
        sum = sum_q4k_s1(row, tid);
    } else if (dtype == 3u) {
        sum = sum_q6k_s1(row, tid);
    } else {
        let cols = params.p[11];
        let chunks = cols / 32u;
        let row_offset = row * params.p[9];
        var chunk = tid;
        loop {
            if (chunk >= chunks) {
                break;
            }
            sum = sum + chunk_s1(dtype, row_offset, chunk, chunk * 8u);
            chunk = chunk + 32u;
        }
    }
    let total = block_reduce(sum, tid);
    workgroupBarrier();
    return total;
}



// --- Caminhos especializados de um token (slot 2) ---
// Escala/minimo Q4_K extraidos dos registradores do cabecalho, sem releituras
// byte a byte; grupos de 64 valores como no kernel dedicado de Q4_K.
fn scale_byte_s2(y: u32, z: u32, w: u32, j: u32) -> u32 {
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
        let scale = scale_byte_s2(y, z, w, j) & 63u;
        let min = scale_byte_s2(y, z, w, j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = scale_byte_s2(y, z, w, j + 4u);
    let sjm4 = scale_byte_s2(y, z, w, j - 4u);
    let sj = scale_byte_s2(y, z, w, j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

fn pair_contrib_s2(word: u32, xl: vec4<f32>, xh: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        dot(nibbles_low_s2(word), xl),
        xl.x + xl.y + xl.z + xl.w,
        dot(nibbles_high_s2(word), xh),
        xh.x + xh.y + xh.z + xh.w,
    );
}

fn group_q4_k_s2(head: vec4<u32>, qa: vec4<u32>, qb: vec4<u32>, g: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s2(head.x & 0xffffu);
    let dmin = f16_to_f32_s2(head.x >> 16u);
    let sc_even = scale_min_regs_s2(head.y, head.z, head.w, g * 2u);
    let sc_odd = scale_min_regs_s2(head.y, head.z, head.w, g * 2u + 1u);
    var t = pair_contrib_s2(qa.x, input[x4 + 0u], input[x4 + 8u]);
    t = t + pair_contrib_s2(qa.y, input[x4 + 1u], input[x4 + 9u]);
    t = t + pair_contrib_s2(qa.z, input[x4 + 2u], input[x4 + 10u]);
    t = t + pair_contrib_s2(qa.w, input[x4 + 3u], input[x4 + 11u]);
    t = t + pair_contrib_s2(qb.x, input[x4 + 4u], input[x4 + 12u]);
    t = t + pair_contrib_s2(qb.y, input[x4 + 5u], input[x4 + 13u]);
    t = t + pair_contrib_s2(qb.z, input[x4 + 6u], input[x4 + 14u]);
    t = t + pair_contrib_s2(qb.w, input[x4 + 7u], input[x4 + 15u]);
    return t.x * (d * sc_even.x) - t.y * (dmin * sc_even.y)
        + t.z * (d * sc_odd.x) - t.w * (dmin * sc_odd.y);
}

fn sum_q4k_s2(row: u32, tid: u32) -> f32 {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let row_bytes = params.p[10];
    let word_base = (row * row_bytes) >> 2u;
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let g = chunk & 3u;
        let hb = word_base + block * 36u;
        let head = vec4<u32>(w2[hb], w2[hb + 1u], w2[hb + 2u], w2[hb + 3u]);
        let qb0 = hb + 4u + g * 8u;
        let qa = vec4<u32>(w2[qb0], w2[qb0 + 1u], w2[qb0 + 2u], w2[qb0 + 3u]);
        let qb = vec4<u32>(w2[qb0 + 4u], w2[qb0 + 5u], w2[qb0 + 6u], w2[qb0 + 7u]);
        sum = sum + group_q4_k_s2(head, qa, qb, g, chunk * 16u);
        chunk = chunk + 32u;
    }
    return sum;
}

fn i8_to_f32_s2(bits: u32) -> f32 {
    let value = i32(bits & 0xffu);
    return f32((value ^ 128) - 128);
}

fn q6_vec_s2(ql: u32, qh: u32, nibble_shift: u32, qh_shift: u32) -> vec4<f32> {
    return vec4<f32>(
        q6_quarter_s2(ql, qh, 0u, nibble_shift, qh_shift),
        q6_quarter_s2(ql, qh, 1u, nibble_shift, qh_shift),
        q6_quarter_s2(ql, qh, 2u, nibble_shift, qh_shift),
        q6_quarter_s2(ql, qh, 3u, nibble_shift, qh_shift),
    );
}

fn unaligned_s2(prev: u32, next: u32, shift: u32, hi_mask: u32) -> u32 {
    return (prev >> shift) | ((next << 16u) & hi_mask);
}

fn pair_q6_k_s2(offset: u32, half: u32, pair: u32, x4: u32) -> f32 {
    let d = f16_to_f32_s2(read_u16_le_s2(offset + 208u));
    let shift = (offset & 3u) * 8u;
    let hi_mask = select(0u, 0xffffffffu, shift != 0u);
    let qa0 = (offset + half * 64u) >> 2u;
    let qb0 = qa0 + 8u;
    let qh0 = (offset + 128u + half * 32u) >> 2u;
    let sc0 = (offset + 192u + half * 8u + pair * 4u) >> 2u;
    let nibble_shift = pair * 4u;
    let qh_shift_a = pair * 4u;
    let qh_shift_b = pair * 4u + 2u;
    let sc_word = unaligned_s2(w2[sc0], w2[sc0 + 1u], shift, hi_mask);
    let sa_lo = i8_to_f32_s2(sc_word);
    let sa_hi = i8_to_f32_s2(sc_word >> 8u);
    let sb_lo = i8_to_f32_s2(sc_word >> 16u);
    let sb_hi = i8_to_f32_s2(sc_word >> 24u);
    var acc_a = 0.0;
    var acc_b = 0.0;
    var pa = w2[qa0];
    var pb = w2[qb0];
    var ph = w2[qh0];
    for (var k = 0u; k < 8u; k = k + 1u) {
        let na = w2[qa0 + k + 1u];
        let nb = w2[qb0 + k + 1u];
        let nh = w2[qh0 + k + 1u];
        let qa = unaligned_s2(pa, na, shift, hi_mask);
        let qb = unaligned_s2(pb, nb, shift, hi_mask);
        let qh = unaligned_s2(ph, nh, shift, hi_mask);
        pa = na;
        pb = nb;
        ph = nh;
        let high = k >= 4u;
        let sa = select(sa_lo, sa_hi, high);
        let sb = select(sb_lo, sb_hi, high);
        acc_a = acc_a + dot(q6_vec_s2(qa, qh, nibble_shift, qh_shift_a), input[x4 + k]) * sa;
        acc_b = acc_b + dot(q6_vec_s2(qb, qh, nibble_shift, qh_shift_b), input[x4 + 8u + k]) * sb;
    }
    return (acc_a + acc_b) * d;
}

fn sum_q6k_s2(row: u32, tid: u32) -> f32 {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let row_offset = row * params.p[10];
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let in_block = chunk & 3u;
        sum = sum + pair_q6_k_s2(row_offset + block * 210u, in_block >> 1u, in_block & 1u, chunk * 16u);
        chunk = chunk + 32u;
    }
    return sum;
}


// Caminho dual Q4_K do slot 2: um workgroup calcula duas linhas do produto,
// reutilizando as leituras da entrada entre elas (como no kernel dedicado).
fn reduce_dual_s2(tid: u32) -> vec2<f32> {
    workgroupBarrier();
    if (tid < 16u) {
        reduction[tid] = reduction[tid] + reduction[tid + 16u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[48u + tid];
    }
    workgroupBarrier();
    if (tid < 8u) {
        reduction[tid] = reduction[tid] + reduction[tid + 8u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[40u + tid];
    }
    workgroupBarrier();
    if (tid < 4u) {
        reduction[tid] = reduction[tid] + reduction[tid + 4u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[36u + tid];
    }
    workgroupBarrier();
    if (tid < 2u) {
        reduction[tid] = reduction[tid] + reduction[tid + 2u];
        reduction[32u + tid] = reduction[32u + tid] + reduction[34u + tid];
    }
    workgroupBarrier();
    if (tid < 1u) {
        reduction[0u] = reduction[0u] + reduction[1u];
        reduction[32u] = reduction[32u] + reduction[33u];
    }
    return vec2<f32>(reduction[0u], reduction[32u]);
}

fn total_q4k_dual_s2(row_a: u32, has_b: bool, tid: u32) -> vec2<f32> {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let row_bytes = params.p[10];
    let base_a = (row_a * row_bytes) >> 2u;
    let base_b = ((row_a + 1u) * row_bytes) >> 2u;
    var sum_a = 0.0;
    var sum_b = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let g = chunk & 3u;
        let x4 = chunk * 16u;
        let hb_a = base_a + block * 36u;
        let head_a = vec4<u32>(w2[hb_a], w2[hb_a + 1u], w2[hb_a + 2u], w2[hb_a + 3u]);
        let qb_a0 = hb_a + 4u + g * 8u;
        let qa_a = vec4<u32>(w2[qb_a0], w2[qb_a0 + 1u], w2[qb_a0 + 2u], w2[qb_a0 + 3u]);
        let qb_a = vec4<u32>(w2[qb_a0 + 4u], w2[qb_a0 + 5u], w2[qb_a0 + 6u], w2[qb_a0 + 7u]);
        sum_a = sum_a + group_q4_k_s2(head_a, qa_a, qb_a, g, x4);
        if (has_b) {
            let hb_b = base_b + block * 36u;
            let head_b = vec4<u32>(w2[hb_b], w2[hb_b + 1u], w2[hb_b + 2u], w2[hb_b + 3u]);
            let qb_b0 = hb_b + 4u + g * 8u;
            let qa_b = vec4<u32>(w2[qb_b0], w2[qb_b0 + 1u], w2[qb_b0 + 2u], w2[qb_b0 + 3u]);
            let qb_b = vec4<u32>(w2[qb_b0 + 4u], w2[qb_b0 + 5u], w2[qb_b0 + 6u], w2[qb_b0 + 7u]);
            sum_b = sum_b + group_q4_k_s2(head_b, qa_b, qb_b, g, x4);
        }
        chunk = chunk + 32u;
    }
    reduction[tid] = sum_a;
    if (has_b) {
        reduction[32u + tid] = sum_b;
    } else {
        reduction[32u + tid] = 0.0;
    }
    return reduce_dual_s2(tid);
}

// Soma da linha `row` do produto 2 (token unico), ja reduzida.
fn total_s2(row: u32, tid: u32) -> f32 {
    let dtype = params.p[4];
    var sum = 0.0;
    if (dtype == 2u) {
        sum = sum_q4k_s2(row, tid);
    } else if (dtype == 3u) {
        sum = sum_q6k_s2(row, tid);
    } else {
        let cols = params.p[11];
        let chunks = cols / 32u;
        let row_offset = row * params.p[10];
        var chunk = tid;
        loop {
            if (chunk >= chunks) {
                break;
            }
            sum = sum + chunk_s2(dtype, row_offset, chunk, chunk * 8u);
            chunk = chunk + 32u;
        }
    }
    let total = block_reduce(sum, tid);
    workgroupBarrier();
    return total;
}



// SwiGLU dual Q4_K: um workgroup calcula gate e up de duas linhas, com a
// entrada lida uma vez por grupo de 64 valores para os quatro produtos.
fn swiglu_dual_q4k(row_a: u32, has_b: bool, tid: u32) -> vec4<f32> {
    let cols = params.p[11];
    let chunks = cols / 64u;
    let rb0 = params.p[8];
    let rb1 = params.p[9];
    let base0a = (row_a * rb0) >> 2u;
    let base0b = ((row_a + 1u) * rb0) >> 2u;
    let base1a = (row_a * rb1) >> 2u;
    let base1b = ((row_a + 1u) * rb1) >> 2u;
    var g_a = 0.0;
    var g_b = 0.0;
    var u_a = 0.0;
    var u_b = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let g = chunk & 3u;
        let x4 = chunk * 16u;
        let hb0a = base0a + block * 36u;
        let head0a = vec4<u32>(w0[hb0a], w0[hb0a + 1u], w0[hb0a + 2u], w0[hb0a + 3u]);
        let q0a = hb0a + 4u + g * 8u;
        let qa0a = vec4<u32>(w0[q0a], w0[q0a + 1u], w0[q0a + 2u], w0[q0a + 3u]);
        let qb0a = vec4<u32>(w0[q0a + 4u], w0[q0a + 5u], w0[q0a + 6u], w0[q0a + 7u]);
        g_a = g_a + group_q4_k_s0(head0a, qa0a, qb0a, g, x4);
        let hb1a = base1a + block * 36u;
        let head1a = vec4<u32>(w1[hb1a], w1[hb1a + 1u], w1[hb1a + 2u], w1[hb1a + 3u]);
        let q1a = hb1a + 4u + g * 8u;
        let qa1a = vec4<u32>(w1[q1a], w1[q1a + 1u], w1[q1a + 2u], w1[q1a + 3u]);
        let qb1a = vec4<u32>(w1[q1a + 4u], w1[q1a + 5u], w1[q1a + 6u], w1[q1a + 7u]);
        u_a = u_a + group_q4_k_s1(head1a, qa1a, qb1a, g, x4);
        if (has_b) {
            let hb0b = base0b + block * 36u;
            let head0b = vec4<u32>(w0[hb0b], w0[hb0b + 1u], w0[hb0b + 2u], w0[hb0b + 3u]);
            let q0b = hb0b + 4u + g * 8u;
            let qa0b = vec4<u32>(w0[q0b], w0[q0b + 1u], w0[q0b + 2u], w0[q0b + 3u]);
            let qb0b = vec4<u32>(w0[q0b + 4u], w0[q0b + 5u], w0[q0b + 6u], w0[q0b + 7u]);
            g_b = g_b + group_q4_k_s0(head0b, qa0b, qb0b, g, x4);
            let hb1b = base1b + block * 36u;
            let head1b = vec4<u32>(w1[hb1b], w1[hb1b + 1u], w1[hb1b + 2u], w1[hb1b + 3u]);
            let q1b = hb1b + 4u + g * 8u;
            let qa1b = vec4<u32>(w1[q1b], w1[q1b + 1u], w1[q1b + 2u], w1[q1b + 3u]);
            let qb1b = vec4<u32>(w1[q1b + 4u], w1[q1b + 5u], w1[q1b + 6u], w1[q1b + 7u]);
            u_b = u_b + group_q4_k_s1(head1b, qa1b, qb1b, g, x4);
        }
        chunk = chunk + 32u;
    }
    reduction[tid] = g_a;
    reduction[32u + tid] = g_b;
    let gate = reduce_dual_s0(tid);
    workgroupBarrier();
    reduction[tid] = u_a;
    reduction[32u + tid] = u_b;
    let up = reduce_dual_s0(tid);
    return vec4<f32>(gate.x, gate.y, up.x, up.y);
}

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let mode = params.p[1];
    let row = wid.x;
    let tid = lid.x;
    if (mode == 1u) {
        // SwiGLU: mesmo workgroup calcula gate e up da linha e combina.
        if (params.p[2] == 2u && params.p[3] == 2u) {
            let row_a = row * 2u;
            if (row_a >= params.p[5]) {
                return;
            }
            let has_b = row_a + 1u < params.p[5];
            let totals = swiglu_dual_q4k(row_a, has_b, tid);
            if (tid == 0u) {
                let silu_a = totals.x / (1.0 + exp(-totals.x));
                out0[row_a] = silu_a * totals.z;
                if (has_b) {
                    let silu_b = totals.y / (1.0 + exp(-totals.y));
                    out0[row_a + 1u] = silu_b * totals.w;
                }
            }
            return;
        }
        let gate = total_s0(row, tid);
        let up = total_s1(row, tid);
        if (tid == 0u) {
            let silu = gate / (1.0 + exp(-gate));
            out0[row] = silu * up;
        }
        return;
    }
    if (mode == 2u) {
        // Epilogo residual: saida = produto + residual.
        if (params.p[2] == 2u) {
            let row_a = row * 2u;
            if (row_a >= params.p[5]) {
                return;
            }
            let has_b = row_a + 1u < params.p[5];
            let totals = total_q4k_dual_s0(row_a, has_b, tid);
            if (tid == 0u) {
                out0[row_a] = totals.x + residual[row_a];
                if (has_b) {
                    out0[row_a + 1u] = totals.y + residual[row_a + 1u];
                }
            }
            return;
        }
        let total = total_s0(row, tid);
        if (tid == 0u) {
            out0[row] = total + residual[row];
        }
        return;
    }
    if (wid.z == 0u) {
        if (params.p[2] == 2u) {
            // Q4_K dual: a grade x conta pares de linhas deste produto.
            let row_a = row * 2u;
            if (row_a >= params.p[5]) {
                return;
            }
            let has_b = row_a + 1u < params.p[5];
            let totals = total_q4k_dual_s0(row_a, has_b, tid);
            if (tid == 0u) {
                out0[row_a] = totals.x;
                if (has_b) {
                    out0[row_a + 1u] = totals.y;
                }
            }
            return;
        }
        if (row >= params.p[5]) {
            return;
        }
        let total = total_s0(row, tid);
        if (tid == 0u) {
            out0[row] = total;
        }
    } else if (wid.z == 1u) {
        if (params.p[3] == 2u) {
            // Q4_K dual: a grade x conta pares de linhas deste produto.
            let row_a = row * 2u;
            if (row_a >= params.p[6]) {
                return;
            }
            let has_b = row_a + 1u < params.p[6];
            let totals = total_q4k_dual_s1(row_a, has_b, tid);
            if (tid == 0u) {
                out1[row_a] = totals.x;
                if (has_b) {
                    out1[row_a + 1u] = totals.y;
                }
            }
            return;
        }
        if (row >= params.p[6]) {
            return;
        }
        let total = total_s1(row, tid);
        if (tid == 0u) {
            out1[row] = total;
        }
    } else {
        if (params.p[4] == 2u) {
            // Q4_K dual: a grade x conta pares de linhas deste produto.
            let row_a = row * 2u;
            if (row_a >= params.p[7]) {
                return;
            }
            let has_b = row_a + 1u < params.p[7];
            let totals = total_q4k_dual_s2(row_a, has_b, tid);
            if (tid == 0u) {
                out2[row_a] = totals.x;
                if (has_b) {
                    out2[row_a + 1u] = totals.y;
                }
            }
            return;
        }
        if (row >= params.p[7]) {
            return;
        }
        let total = total_s2(row, tid);
        if (tid == 0u) {
            out2[row] = total;
        }
    }
}
