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


var<workgroup> reduction: array<f32, 32>;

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

// Soma da linha `row` do produto 0 (token unico), ja reduzida.
fn total_s0(row: u32, tid: u32) -> f32 {
    let cols = params.p[11];
    let chunks = cols / 32u;
    let row_offset = row * params.p[8];
    let x_base4 = 0u;
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        sum = sum + chunk_s0(params.p[2], row_offset, chunk, x_base4 + chunk * 8u);
        chunk = chunk + 32u;
    }
    let total = block_reduce(sum, tid);
    workgroupBarrier();
    return total;
}


// Soma da linha `row` do produto 1 (token unico), ja reduzida.
fn total_s1(row: u32, tid: u32) -> f32 {
    let cols = params.p[11];
    let chunks = cols / 32u;
    let row_offset = row * params.p[9];
    let x_base4 = 0u;
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        sum = sum + chunk_s1(params.p[3], row_offset, chunk, x_base4 + chunk * 8u);
        chunk = chunk + 32u;
    }
    let total = block_reduce(sum, tid);
    workgroupBarrier();
    return total;
}


// Soma da linha `row` do produto 2 (token unico), ja reduzida.
fn total_s2(row: u32, tid: u32) -> f32 {
    let cols = params.p[11];
    let chunks = cols / 32u;
    let row_offset = row * params.p[10];
    let x_base4 = 0u;
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        sum = sum + chunk_s2(params.p[4], row_offset, chunk, x_base4 + chunk * 8u);
        chunk = chunk + 32u;
    }
    let total = block_reduce(sum, tid);
    workgroupBarrier();
    return total;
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
        let total = total_s0(row, tid);
        if (tid == 0u) {
            out0[row] = total + residual[row];
        }
        return;
    }
    if (wid.z == 0u) {
        if (row >= params.p[5]) {
            return;
        }
        let total = total_s0(row, tid);
        if (tid == 0u) {
            out0[row] = total;
        }
    } else if (wid.z == 1u) {
        if (row >= params.p[6]) {
            return;
        }
        let total = total_s1(row, tid);
        if (tid == 0u) {
            out1[row] = total;
        }
    } else {
        if (row >= params.p[7]) {
            return;
        }
        let total = total_s2(row, tid);
        if (tid == 0u) {
            out2[row] = total;
        }
    }
}
