// Combine das hyper-connections no lugar:
// `residual[s * width + g] += block[g] * 2 * sigmoid(inject[s])`.
// Uma thread por elemento; o peso por fluxo usa a sigmoide determinística
// (`common_math`) para bater bit a bit com `math::sigmoid` do CPU.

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
    let idx = wid.x * 64u + lid.x;
    if (idx >= width * streams) {
        return;
    }
    let stream = idx / width;
    let feature = idx % width;
    let weight = 2.0 * lob_sigmoid(inject[stream]);
    residual[idx] = fma(block[feature], weight, residual[idx]);
}
