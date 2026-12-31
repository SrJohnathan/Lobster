// Escrita de K/V F32 no cache q4_0 do dispositivo, no mesmo layout de blocos
// de 32 valores / 18 bytes do `qwen4::q4_0::quantize_block` do CPU:
// `d = max / -8` (o valor de maior módulo decide o sinal), `d` em F16 RNE,
// `inverso = 1/d` determinístico, quants `trunc(clamp(valor * inverso + 8.5,
// 0, 15))` com nibble baixo para `j` e alto para `j+16`.
//
// Um grupo de trabalho (32 threads) processa um par de blocos (64 valores =
// 36 bytes = 9 palavras u32) de K e de V; as threads 0 e 1 quantizam K e V em
// um array compartilhado de bytes e as threads 0..8 empacotam as palavras
// little-endian. O par de blocos garante alinhamento de 4 bytes (exige
// `head_dim % 64 == 0`, validado no host).
// p[0]=n_kv, p[1]=head_dim, p[2]=capacity, p[3]=position.

// include: common_math
// include: f16_bits

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> values: array<u32>;

// K ocupa [0..36) e V ocupa [36..72), um byte por posição.
var<workgroup> bytes: array<u32, 72>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_kv = params.p[0];
    let head_dim = params.p[1];
    let capacity = params.p[2];
    let position = params.p[3];
    let blocks_per_row = head_dim / 32u;
    let pairs_per_row = blocks_per_row / 2u;
    let pair_index = wid.x;
    let kv = pair_index / pairs_per_row;
    let pair = pair_index % pairs_per_row;
    if (kv >= n_kv) {
        return;
    }
    let tid = lid.x;
    let zero = params.p[15];
    if (tid < 2u) {
        let is_value = tid == 1u;
        let base_off = tid * 36u;
        for (var blk = 0u; blk < 2u; blk = blk + 1u) {
            let src = kv * head_dim + (pair * 2u + blk) * 32u;
            var amax = 0.0;
            var maxv = 0.0;
            for (var j = 0u; j < 32u; j = j + 1u) {
                let raw = select(k[src + j], v[src + j], is_value);
                let finite = (bitcast<u32>(raw) & 0x7fffffffu) < 0x7f800000u;
                let value = select(0.0, raw, finite);
                let absv = abs(value);
                if (absv > amax) {
                    amax = absv;
                    maxv = value;
                }
            }
            let d = lob_div(maxv, -8.0);
            let d_finite = (bitcast<u32>(d) & 0x7f800000u) != 0x7f800000u;
            let inverse = select(0.0, lob_recip(d), d != 0.0 && d_finite);
            let bits = f32_to_f16_bits(d);
            let byte_base = base_off + blk * 18u;
            bytes[byte_base] = bits & 0xffu;
            bytes[byte_base + 1u] = (bits >> 8u) & 0xffu;
            for (var j = 0u; j < 16u; j = j + 1u) {
                let raw0 = select(k[src + j], v[src + j], is_value);
                let raw1 = select(k[src + j + 16u], v[src + j + 16u], is_value);
                let x0 = lob_mul(raw0, inverse, zero);
                let x1 = lob_mul(raw1, inverse, zero);
                let xi0 = u32(clamp(x0 + 8.5, 0.0, 15.0));
                let xi1 = u32(clamp(x1 + 8.5, 0.0, 15.0));
                bytes[byte_base + 2u + j] = xi0 | (xi1 << 4u);
            }
        }
    }
    workgroupBarrier();
    if (tid < 9u) {
        var kw = 0u;
        var vw = 0u;
        for (var b = 0u; b < 4u; b = b + 1u) {
            kw = kw | (bytes[tid * 4u + b] << (b * 8u));
            vw = vw | (bytes[36u + tid * 4u + b] << (b * 8u));
        }
        let byte_offset = ((kv * capacity + position) * blocks_per_row + pair * 2u) * 18u;
        let word = byte_offset / 4u + tid;
        keys[word] = kw;
        values[word] = vw;
    }
}
