// RMSNorm por linha: output[row, i] = input[row, i] * weight[i] / sqrt(mean(x^2) + eps).
// Um grupo de trabalho (64 threads) por linha; usado para rank 1 (rows = 1) e lote.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> weight: array<f32>;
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
    let n = params.p[0];
    let rows = params.p[1];
    let epsilon = bitcast<f32>(params.p[2]);
    if (row >= rows) {
        return;
    }
    let tid = lid.x;
    let base = row * n;
    var sum = 0.0;
    var index = tid;
    loop {
        if (index >= n) {
            break;
        }
        let value = input[base + index];
        sum = sum + value * value;
        index = index + 64u;
    }
    let total = block_reduce(sum, tid);
    let scale = 1.0 / sqrt(total / f32(n) + epsilon);
    index = tid;
    loop {
        if (index >= n) {
            break;
        }
        output[base + index] = input[base + index] * scale * weight[index];
        index = index + 64u;
    }
}
