// Produto matriz-vetor com peso Q4_K consumido em grupos de 64 valores.
// Contrato: p[1]=rows, p[2]=cols, p[3]=batch, p[4]=row_bytes; colunas
// múltiplas de 256 (bloco Q4_K). Cada thread processa um grupo inteiro
// (64 valores = 2 sub-blocos) lendo cada palavra dos qs uma única vez.
// Blocos Q4_K têm 144 bytes = 9 vec4<u32>: o primeiro vec4 traz d/dmin
// (componente x) e os 12 bytes de escalas (y, z, w); os 8 vec4 seguintes são
// os qs (32 bytes por grupo de 64 valores, alinhados em 16 bytes).

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> reduction: array<f32, 32>;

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

// Extrai o byte `j` (0..11) do vetor de escalas armazenado em head.y/z/w.
fn scale_byte(head: vec4<u32>, j: u32) -> u32 {
    var word = head.w;
    var shift = (j - 8u) * 8u;
    if (j < 4u) {
        word = head.y;
        shift = j * 8u;
    } else if (j < 8u) {
        word = head.z;
        shift = (j - 4u) * 8u;
    }
    return (word >> shift) & 0xffu;
}

fn scale_min(head: vec4<u32>, j: u32) -> vec2<f32> {
    if (j < 4u) {
        let scale = scale_byte(head, j) & 63u;
        let min = scale_byte(head, j + 4u) & 63u;
        return vec2<f32>(f32(scale), f32(min));
    }
    let sj4 = scale_byte(head, j + 4u);
    let sjm4 = scale_byte(head, j - 4u);
    let sj = scale_byte(head, j);
    let scale = (sj4 & 0x0fu) | ((sjm4 >> 6u) << 4u);
    let min = (sj4 >> 4u) | ((sj >> 6u) << 4u);
    return vec2<f32>(f32(scale), f32(min));
}

// Contribuição de uma palavra dos qs: (acc par, soma_x par, acc ímpar, soma_x ímpar).
fn pair_contrib(word: u32, xl: vec4<f32>, xh: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        dot(nibbles_low(word), xl),
        xl.x + xl.y + xl.z + xl.w,
        dot(nibbles_high(word), xh),
        xh.x + xh.y + xh.z + xh.w,
    );
}

// Soma um grupo de 64 valores (sub-blocos par e ímpar do mesmo grupo de qs).
fn group_q4_k(block16: u32, g: u32, x4: u32) -> f32 {
    let head = weight[block16];
    let d = f16_to_f32(head.x & 0xffffu);
    let dmin = f16_to_f32(head.x >> 16u);
    let qa = weight[block16 + 1u + g * 2u];
    let qb = weight[block16 + 2u + g * 2u];
    let sc_even = scale_min(head, g * 2u);
    let sc_odd = scale_min(head, g * 2u + 1u);
    var t = pair_contrib(qa.x, input[x4 + 0u], input[x4 + 8u]);
    t = t + pair_contrib(qa.y, input[x4 + 1u], input[x4 + 9u]);
    t = t + pair_contrib(qa.z, input[x4 + 2u], input[x4 + 10u]);
    t = t + pair_contrib(qa.w, input[x4 + 3u], input[x4 + 11u]);
    t = t + pair_contrib(qb.x, input[x4 + 4u], input[x4 + 12u]);
    t = t + pair_contrib(qb.y, input[x4 + 5u], input[x4 + 13u]);
    t = t + pair_contrib(qb.z, input[x4 + 6u], input[x4 + 14u]);
    t = t + pair_contrib(qb.w, input[x4 + 7u], input[x4 + 15u]);
    return t.x * (d * sc_even.x) - t.y * (dmin * sc_even.y)
        + t.z * (d * sc_odd.x) - t.w * (dmin * sc_odd.y);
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
    let row16 = (row * row_bytes) >> 4u;
    let x_base4 = (token * cols) >> 2u;
    let tid = lid.x;
    var sum = 0.0;
    var chunk = tid;
    loop {
        if (chunk >= chunks) {
            break;
        }
        let block = chunk >> 2u;
        let g = chunk & 3u;
        sum = sum + group_q4_k(row16 + block * 9u, g, x_base4 + chunk * 16u);
        chunk = chunk + 32u;
    }
    let total = block_reduce(sum, tid);
    if (tid == 0u) {
        output[token * rows + row] = total;
    }
}
