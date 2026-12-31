// Conv causal depthwise + SiLU com histórico persistente (delta net).
// `input`/`output` têm `channels` valores; `weight` é `[channels, kernel]` em
// `c * kernel + j`; `history` tem `(kernel - 1) * channels` valores em ordem
// cronológica (mais antigo primeiro). Cada thread cuida de um canal: lê o
// histórico antigo, grava a saída e desloca o histórico do seu canal, sem
// conflito entre threads.
// A ordem segue o kernel AVX2 do CPU: o tap atual entra primeiro (multiplicação
// arredondada) e os taps do histórico somam com FMA em ordem; o SiLU usa
// `exp` de Cephes e divisão exata (`lob_div`).

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> history: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let channels = params.p[0];
    let kernel = params.p[1];
    let c = wid.x * 64u + lid.x;
    if (c >= channels) {
        return;
    }
    let rows = kernel - 1u;
    let zero = params.p[15];
    var sum = lob_mul(input[c], weight[c * kernel + rows], zero);
    for (var j = 0u; j < rows; j = j + 1u) {
        sum = lob_bar(fma(history[j * channels + c], weight[c * kernel + j], sum), zero);
    }
    output[c] = lob_div(sum, 1.0 + lob_exp(-sum));
    if (rows > 0u) {
        for (var j = 0u; j + 1u < rows; j = j + 1u) {
            history[j * channels + c] = history[(j + 1u) * channels + c];
        }
        history[(rows - 1u) * channels + c] = input[c];
    }
}
