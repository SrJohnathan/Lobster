// Mistura com gate sigmoide das hyper-connections:
// `output[g] = scale * sum_s xn[s * width + g] * sigmoid(gate[s * width + g])`.
// Uma thread por feature; a sigmoide e o acumulador `fma(xn, sigmoid, soma)`
// seguem o kernel AVX2 do CPU bit a bit (via `common_math`).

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
    let scale = bitcast<f32>(params.p[2]);
    let g = wid.x * 64u + lid.x;
    if (g >= width) {
        return;
    }
    var sum = 0.0;
    for (var s = 0u; s < streams; s = s + 1u) {
        let idx = s * width + g;
        let sig = lob_recip(1.0 + lob_exp(-gate[idx]));
        sum = lob_bar(fma(xn[idx], sig, sum), params.p[15]);
    }
    output[g] = sum * scale;
}
