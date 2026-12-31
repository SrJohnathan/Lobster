// Quantização Q8_0 da ativação no dispositivo, no layout que o kernel
// `mat_mul_q8_0` consome: 9 `vec4<f32>` por bloco de 32 valores (o primeiro
// com `(d_a, 0, 0, 0)` e os oito seguintes com os 32 quants inteiros em f32).
//
// A conta reproduz `q8_0::quantize_block` do CPU: `d = max / 127`, escala
// guardada em F16 (empate ao par), `inverso = 1 / d`, quants
// `round(v * inverso)` com empate para longe do zero, limitados a -127..=127.
// A divisão e o recíproco usam `lob_div`/`lob_recip` (arredondamento exato,
// `common_math`) e `scaled` passa por `lob_mul` para o driver não fundir a
// multiplicação na subtração da fração. A conversão F16 e o arredondamento
// usam operações inteiras (o shader não depende de `round` nem de conversão
// F16 do driver). Um grupo de trabalho (32 threads) processa um bloco; a
// redução do máximo é em árvore.

// include: common_math
// include: f16_bits

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;

var<workgroup> max_vals: array<f32, 32>;
var<workgroup> quants: array<i32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cols = params.p[0];
    let batch = params.p[1];
    let chunks = params.p[2];
    let chunk = wid.x;
    let token = wid.y;
    if (chunk >= chunks || token >= batch) {
        return;
    }
    let tid = lid.x;
    let base = token * cols + chunk * 32u;
    let v = input[base + tid];
    // Valores não finitos são ignorados no máximo e quantizados como zero,
    // como em `q8_0::quantize_block` do CPU.
    let finite = (bitcast<u32>(v) & 0x7fffffffu) < 0x7f800000u;
    max_vals[tid] = select(0.0, abs(v), finite);
    workgroupBarrier();
    if (tid < 16u) {
        max_vals[tid] = max(max_vals[tid], max_vals[tid + 16u]);
    }
    workgroupBarrier();
    if (tid < 8u) {
        max_vals[tid] = max(max_vals[tid], max_vals[tid + 8u]);
    }
    workgroupBarrier();
    if (tid < 4u) {
        max_vals[tid] = max(max_vals[tid], max_vals[tid + 4u]);
    }
    workgroupBarrier();
    if (tid < 2u) {
        max_vals[tid] = max(max_vals[tid], max_vals[tid + 2u]);
    }
    workgroupBarrier();
    if (tid < 1u) {
        max_vals[0] = max(max_vals[0], max_vals[1]);
    }
    workgroupBarrier();
    let max_abs = max_vals[0];
    let d = lob_div(max_abs, bitcast<f32>(params.p[3]));
    let stored = f16_to_f32(f32_to_f16_bits(d));
    let inverse = select(0.0, lob_recip(d), d > 0.0);
    let scaled = lob_mul(v, inverse, params.p[15]);
    let truncated = i32(scaled);
    let fraction = scaled - f32(truncated);
    var q = truncated;
    if (fraction >= 0.5) {
        q = truncated + 1;
    }
    if (fraction <= -0.5) {
        q = truncated - 1;
    }
    q = clamp(q, -127, 127);
    if (inverse == 0.0 || !finite) {
        q = 0;
    }
    quants[tid] = q;
    workgroupBarrier();
    // 9 vec4 por bloco, transpostos por palavra: a escala em `base + chunk` e
    // cada grupo de 4 quants em `base + chunks + k*chunks + chunk`.
    let out_base = token * chunks * 9u;
    if (tid == 0u) {
        output[out_base + chunk] = vec4<f32>(stored, 0.0, 0.0, 0.0);
    }
    if (tid < 8u) {
        let base_q = tid * 4u;
        output[out_base + chunks + tid * chunks + chunk] = vec4<f32>(
            f32(quants[base_q]),
            f32(quants[base_q + 1u]),
            f32(quants[base_q + 2u]),
            f32(quants[base_q + 3u]),
        );
    }
}
