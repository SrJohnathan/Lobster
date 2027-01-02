// Combine das hyper-connections em lote, no lugar:
// residual[t * streams * width + s * width + g] +=
//     block[t * width + g] * 2 * sigmoid(inject[t * streams + s]).
// Uma thread por elemento; a sigmoide segue common_math (bit a bit com o CPU).

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> residual: array<f32>;
@group(0) @binding(2) var<storage, read_write> block: array<f32>;
@group(0) @binding(3) var<storage, read_write> inject: array<f32>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let width = params.p[0];
    let streams = params.p[1];
    let batch = params.p[2];
    let idx = wid.x * 64u + lid.x;
    if (idx >= batch * streams * width) {
        return;
    }
    let per_token = streams * width;
    let token = idx / per_token;
    let rem = idx % per_token;
    let stream = rem / width;
    let feature = rem % width;
    let weight = 2.0 * lob_sigmoid(inject[token * streams + stream]);
    residual[idx] = fma(block[token * width + feature], weight, residual[idx]);
}
