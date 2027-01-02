// Mistura com gate sigmoide em lote: output[t * width + g] =
// scale * sum_s xn[(t * streams + s) * width + g] *
// sigmoid(gate[(t * streams + s) * width + g]).
// Uma thread por (token, feature); a ordem da soma por token é a mesma de
// hc_sigmoid_mix (via common_math, bit a bit com o CPU).

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> xn: array<f32>;
@group(0) @binding(2) var<storage, read_write> gate: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let width = params.p[0];
    let streams = params.p[1];
    let batch = params.p[3];
    let scale = bitcast<f32>(params.p[2]);
    let g = wid.x * 64u + lid.x;
    if (g >= batch * width) {
        return;
    }
    let token = g / width;
    let feature = g % width;
    var sum = 0.0;
    for (var s = 0u; s < streams; s = s + 1u) {
        let idx = (token * streams + s) * width + feature;
        let sig = lob_recip(1.0 + lob_exp(-gate[idx]));
        sum = lob_bar(fma(xn[idx], sig, sum), params.p[15]);
    }
    output[g] = sum * scale;
}
