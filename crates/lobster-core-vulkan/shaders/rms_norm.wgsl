// RMSNorm por linha: output[row, i] = input[row, i] * weight[i] / sqrt(mean(x^2) + eps).
// Um grupo de trabalho (256 threads) por linha; usado para rank 1 (rows = 1) e lote.
// Valores até 2048 elementos ficam em registradores entre as duas passagens,
// evitando reler a entrada; acima disso a cauda é relida da memória.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> reduction: array<f32, 256>;

@compute @workgroup_size(256)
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
    var vals: array<f32, 8>;
    var sum = 0.0;
    // Primeira faixa: até 8 valores por thread (2048 no total) em registradores.
    for (var i = 0u; i < 8u; i = i + 1u) {
        let idx = tid + i * 256u;
        if (idx < n) {
            let v = input[base + idx];
            vals[i] = v;
            sum = sum + v * v;
        }
    }
    // Cauda para n > 2048: apenas soma quadrados (será relida na segunda passagem).
    var index = 2048u + tid;
    loop {
        if (index >= n) {
            break;
        }
        let v = input[base + index];
        sum = sum + v * v;
        index = index + 256u;
    }
    // Redução em árvore até 32 parciais; cada thread soma as 32 parciais.
    reduction[tid] = sum;
    workgroupBarrier();
    if (tid < 128u) {
        reduction[tid] = reduction[tid] + reduction[tid + 128u];
    }
    workgroupBarrier();
    if (tid < 64u) {
        reduction[tid] = reduction[tid] + reduction[tid + 64u];
    }
    workgroupBarrier();
    if (tid < 32u) {
        reduction[tid] = reduction[tid] + reduction[tid + 32u];
    }
    workgroupBarrier();
    var total = 0.0;
    for (var i = 0u; i < 32u; i = i + 1u) {
        total = total + reduction[i];
    }
    let scale = 1.0 / sqrt(total / f32(n) + epsilon);
    for (var i = 0u; i < 8u; i = i + 1u) {
        let idx = tid + i * 256u;
        if (idx < n) {
            output[base + idx] = vals[i] * scale * weight[idx];
        }
    }
    index = 2048u + tid;
    loop {
        if (index >= n) {
            break;
        }
        output[base + index] = input[base + index] * scale * weight[index];
        index = index + 256u;
    }
}
