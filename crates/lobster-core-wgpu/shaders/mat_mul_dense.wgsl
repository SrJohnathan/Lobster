// Produto matriz-matriz denso em F32: output[token, row] = dot(weight[row], input[token]).
// Um grupo de trabalho (64 threads) por linha de saída e por token do lote.
// Layouts (row-major): weight [rows, cols], input [batch, cols], output [batch, rows].

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> reduction: array<f32, 64>;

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
    let rows = params.p[0];
    let cols = params.p[1];
    let batch = params.p[2];
    if (row >= rows || token >= batch) {
        return;
    }
    let tid = lid.x;
    var sum = 0.0;
    var col = tid;
    loop {
        if (col >= cols) {
            break;
        }
        sum = sum + weight[row * cols + col] * input[token * cols + col];
        col = col + 64u;
    }
    let total = block_reduce(sum, tid);
    if (tid == 0u) {
        output[token * rows + row] = total;
    }
}
