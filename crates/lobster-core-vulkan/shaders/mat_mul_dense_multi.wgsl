// Produto matriz-matriz denso em F32 com até 4 tokens por grupo.
// p[0]=rows, p[1]=cols, p[2]=batch.
// Layouts (row-major): weight [rows, cols], input [batch, cols],
// output [batch, rows]. Cada thread lê a mesma coluna do peso para os 4
// tokens do grupo; tokens além de `batch` repetem o último e não são escritos.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> reduction: array<f32, 256>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let base = wid.y * 4u;
    let rows = params.p[0];
    let cols = params.p[1];
    let batch = params.p[2];
    if (row >= rows || base >= batch) {
        return;
    }
    let t0 = base;
    let t1 = min(base + 1u, batch - 1u);
    let t2 = min(base + 2u, batch - 1u);
    let t3 = min(base + 3u, batch - 1u);
    let row_base = row * cols;
    let i0 = t0 * cols;
    let i1 = t1 * cols;
    let i2 = t2 * cols;
    let i3 = t3 * cols;
    let tid = lid.x;
    var s0 = 0.0;
    var s1 = 0.0;
    var s2 = 0.0;
    var s3 = 0.0;
    var col = tid;
    loop {
        if (col >= cols) {
            break;
        }
        let w = weight[row_base + col];
        s0 = s0 + w * input[i0 + col];
        s1 = s1 + w * input[i1 + col];
        s2 = s2 + w * input[i2 + col];
        s3 = s3 + w * input[i3 + col];
        col = col + 64u;
    }
    reduction[tid] = s0;
    reduction[64u + tid] = s1;
    reduction[128u + tid] = s2;
    reduction[192u + tid] = s3;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            reduction[tid] = reduction[tid] + reduction[tid + stride];
            reduction[64u + tid] = reduction[64u + tid] + reduction[64u + tid + stride];
            reduction[128u + tid] = reduction[128u + tid] + reduction[128u + tid + stride];
            reduction[192u + tid] = reduction[192u + tid] + reduction[192u + tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        if (base < batch) {
            output[base * rows + row] = reduction[0];
        }
        if (base + 1u < batch) {
            output[(base + 1u) * rows + row] = reduction[64];
        }
        if (base + 2u < batch) {
            output[(base + 2u) * rows + row] = reduction[128];
        }
        if (base + 3u < batch) {
            output[(base + 3u) * rows + row] = reduction[192];
        }
    }
}
