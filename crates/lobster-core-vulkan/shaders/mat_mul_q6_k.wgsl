// Produto matriz-vetor com peso Q6_K consumido em pares de quartetos (64 valores).
// Contrato: p[1]=rows, p[2]=cols, p[3]=batch, p[4]=row_bytes; colunas
// múltiplas de 256 (bloco Q6_K). Cada thread processa 64 valores (2 quartetos
// de 32) lendo as palavras de qh uma única vez para o par e as escalas em
// duas palavras de 32 bits. Blocos Q6_K têm 210 bytes (não múltiplo de 4),
// então cada bloco é lido por uma janela deslizante de palavras alinhadas:
// uma carga por palavra em vez de duas, com deslocamento de 0 ou 16 bits
// conforme o alinhamento do bloco.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<u32>;
@group(0) @binding(2) var<storage, read_write> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> reduction: array<f32, 32>;

fn read_u16_le(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift <= 16u) {
        return (weight[word] >> shift) & 0xffffu;
    }
    return ((weight[word] >> shift) | (weight[word + 1u] << (32u - shift))) & 0xffffu;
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

// Converte o byte menos significativo de `bits` em int8 com sinal, como f32.
fn i8_to_f32(bits: u32) -> f32 {
    let value = i32(bits & 0xffu);
    return f32((value ^ 128) - 128);
}

fn q6_quarter(ql_word: u32, qh_word: u32, byte: u32, nibble_shift: u32, qh_shift: u32) -> f32 {
    let ql = (ql_word >> (byte * 8u + nibble_shift)) & 15u;
    let qh = (qh_word >> (byte * 8u + qh_shift)) & 3u;
    return f32(i32(ql | (qh << 4u)) - 32);
}

fn q6_vec(ql: u32, qh: u32, nibble_shift: u32, qh_shift: u32) -> vec4<f32> {
    return vec4<f32>(
        q6_quarter(ql, qh, 0u, nibble_shift, qh_shift),
        q6_quarter(ql, qh, 1u, nibble_shift, qh_shift),
        q6_quarter(ql, qh, 2u, nibble_shift, qh_shift),
        q6_quarter(ql, qh, 3u, nibble_shift, qh_shift),
    );
}

// Extrai a palavra desalinhada a partir de duas palavras alinhadas
// consecutivas; `hi_mask` é zero quando o bloco já está alinhado.
fn unaligned(prev: u32, next: u32, shift: u32, hi_mask: u32) -> u32 {
    return (prev >> shift) | ((next << 16u) & hi_mask);
}

// Soma um par de quartetos (64 valores) do bloco Q6_K em `offset`.
// `half` seleciona a metade de 128 valores e `pair` o par de quartetos
// (0 = quartetos 0/1, 1 = quartetos 2/3); as palavras de qh são lidas uma
// única vez para os dois quartetos.
fn pair_q6_k(offset: u32, half: u32, pair: u32, x4: u32) -> f32 {
    let d = f16_to_f32(read_u16_le(offset + 208u));
    let shift = (offset & 3u) * 8u;
    let hi_mask = select(0u, 0xffffffffu, shift != 0u);
    let qa0 = (offset + half * 64u) >> 2u;
    let qb0 = qa0 + 8u;
    let qh0 = (offset + 128u + half * 32u) >> 2u;
    let sc0 = (offset + 192u + half * 8u + pair * 4u) >> 2u;
    let nibble_shift = pair * 4u;
    let qh_shift_a = pair * 4u;
    let qh_shift_b = pair * 4u + 2u;
    // As duas escalas int8 do par ficam nos 16 bits baixos e altos da mesma
    // palavra desalinhada.
    let sc_word = unaligned(weight[sc0], weight[sc0 + 1u], shift, hi_mask);
    let sa_lo = i8_to_f32(sc_word);
    let sa_hi = i8_to_f32(sc_word >> 8u);
    let sb_lo = i8_to_f32(sc_word >> 16u);
    let sb_hi = i8_to_f32(sc_word >> 24u);
    var acc_a = 0.0;
    var acc_b = 0.0;
    var pa = weight[qa0];
    var pb = weight[qb0];
    var ph = weight[qh0];
    for (var k = 0u; k < 8u; k = k + 1u) {
        let na = weight[qa0 + k + 1u];
        let nb = weight[qb0 + k + 1u];
        let nh = weight[qh0 + k + 1u];
        let qa = unaligned(pa, na, shift, hi_mask);
        let qb = unaligned(pb, nb, shift, hi_mask);
        let qh = unaligned(ph, nh, shift, hi_mask);
        pa = na;
        pb = nb;
        ph = nh;
        let high = k >= 4u;
        let sa = select(sa_lo, sa_hi, high);
        let sb = select(sb_lo, sb_hi, high);
        acc_a = acc_a + dot(q6_vec(qa, qh, nibble_shift, qh_shift_a), input[x4 + k]) * sa;
        acc_b = acc_b + dot(q6_vec(qb, qh, nibble_shift, qh_shift_b), input[x4 + 8u + k]) * sb;
    }
    return (acc_a + acc_b) * d;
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
    let rows = params.p[1];
    let cols = params.p[2];
    let batch = params.p[3];
    let row_bytes = params.p[4];
    if (row >= rows || token >= batch) {
        return;
    }
    let chunks = cols / 64u;
    let row_offset = row * row_bytes;
    let x_base4 = (token * cols) >> 2u;
    let tid = lid.x;
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let in_block = chunk & 3u;
        sum = sum + pair_q6_k(
            row_offset + block * 210u,
            in_block >> 1u,
            in_block & 1u,
            x_base4 + chunk * 16u,
        );
        chunk = chunk + 32u;
    }
    let total = block_reduce(sum, tid);
    if (tid == 0u) {
        output[token * rows + row] = total;
    }
}
