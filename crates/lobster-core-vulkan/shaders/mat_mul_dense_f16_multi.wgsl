// Produto matriz-matriz denso com peso F16 cru: até 4 linhas × 8 tokens por grupo.
// O peso chega em F16 little-endian (dois valores por u32) e é decodificado no
// shader; a entrada e a saída continuam F32. Cada grupo calcula um bloco de
// 4 linhas de saída para 8 tokens, amortizando a decodificação F16, as cargas
// do peso e a sobrecarga de despacho de muitos grupos pequenos.
// p[0]=rows, p[1]=cols, p[2]=batch.
// Layouts (row-major): weight [rows, cols], input [batch, cols],
// output [batch, rows]. Tokens além de `batch` repetem o último e não são escritos.
// Limite de segurança: `row * cols + col` está dentro do número de elementos do peso.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<u32>;
@group(0) @binding(2) var<storage, read_write> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

const ROWS_PER_GROUP: u32 = 4u;
const TOKENS_PER_GROUP: u32 = 8u;

var<workgroup> reduction: array<f32, 512>;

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

fn read_weight(index: u32) -> f32 {
    let word = weight[index >> 1u];
    let bits = (word >> ((index & 1u) * 16u)) & 0xffffu;
    return f16_to_f32(bits);
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = params.p[0];
    let cols = params.p[1];
    let batch = params.p[2];
    let base = wid.y * TOKENS_PER_GROUP;
    if (base >= batch) {
        return;
    }
    let last = batch - 1u;
    let i0 = min(base, last) * cols;
    let i1 = min(base + 1u, last) * cols;
    let i2 = min(base + 2u, last) * cols;
    let i3 = min(base + 3u, last) * cols;
    let i4 = min(base + 4u, last) * cols;
    let i5 = min(base + 5u, last) * cols;
    let i6 = min(base + 6u, last) * cols;
    let i7 = min(base + 7u, last) * cols;
    let tid = lid.x;
    for (var rr = 0u; rr < ROWS_PER_GROUP; rr = rr + 1u) {
        let row = wid.x * ROWS_PER_GROUP + rr;
        if (row < rows) {
            let row_base = row * cols;
            var s0 = 0.0;
            var s1 = 0.0;
            var s2 = 0.0;
            var s3 = 0.0;
            var s4 = 0.0;
            var s5 = 0.0;
            var s6 = 0.0;
            var s7 = 0.0;
            var col = tid;
            loop {
                if (col >= cols) {
                    break;
                }
                let w = read_weight(row_base + col);
                s0 = s0 + w * input[i0 + col];
                s1 = s1 + w * input[i1 + col];
                s2 = s2 + w * input[i2 + col];
                s3 = s3 + w * input[i3 + col];
                s4 = s4 + w * input[i4 + col];
                s5 = s5 + w * input[i5 + col];
                s6 = s6 + w * input[i6 + col];
                s7 = s7 + w * input[i7 + col];
                col = col + 64u;
            }
            reduction[tid] = s0;
            reduction[64u + tid] = s1;
            reduction[128u + tid] = s2;
            reduction[192u + tid] = s3;
            reduction[256u + tid] = s4;
            reduction[320u + tid] = s5;
            reduction[384u + tid] = s6;
            reduction[448u + tid] = s7;
            workgroupBarrier();
            var stride = 32u;
            loop {
                if (stride == 0u) {
                    break;
                }
                if (tid < stride) {
                    for (var k = 0u; k < 8u; k = k + 1u) {
                        let offset = k * 64u + tid;
                        reduction[offset] = reduction[offset] + reduction[offset + stride];
                    }
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            if (tid == 0u) {
                for (var k = 0u; k < 8u; k = k + 1u) {
                    if (base + k < batch) {
                        output[(base + k) * rows + row] = reduction[k * 64u];
                    }
                }
            }
            workgroupBarrier();
        }
    }
}
