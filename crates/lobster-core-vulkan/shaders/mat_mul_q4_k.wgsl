// Produto matriz-matriz/vetor com peso Q4_K consumido bloco a bloco.
// Mesmo contrato de parâmetros do shader genérico:
// p[1]=rows, p[2]=cols, p[3]=batch, p[4]=row_bytes.
// Blocos Q4_K têm 144 bytes (múltiplo de 4) e linhas múltiplas de 144 bytes,
// então cabeçalho e qs ficam alinhados em palavras de 32 bits.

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

fn chunk_q4_k(offset: u32, sub: u32, x4: u32) -> f32 {
    let header = offset >> 2u;
    let d = f16_to_f32(weight[header] & 0xffffu);
    let dmin = f16_to_f32(weight[header] >> 16u);
    let group = sub >> 1u;
    let high = sub & 1u;
    let sc = scale_min(offset + 4u, group * 2u + high);
    let qs_base = (offset + 16u + group * 32u) >> 2u;
    var acc = 0.0;
    var sum_x = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = weight[qs_base + k];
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
        sum = sum + chunk_q4_k(
            row_offset + block * 144u,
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
