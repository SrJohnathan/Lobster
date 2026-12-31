// Ativação dos parâmetros da delta net:
// `beta[h] = sigmoid(raw[h])` e
// `gate[h] = softplus(raw[n_v + h] + dt[h]) * ssm_a[h]`,
// com `softplus(x) = x` para `x > 20` e `log(1 + exp(x))` caso contrário.
// Usa o módulo numérico comum para bater bit a bit com `qwen4::math` do CPU.

// include: common_math

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> raw: array<f32>;
@group(0) @binding(2) var<storage, read_write> dt: array<f32>;
@group(0) @binding(3) var<storage, read_write> ssm_a: array<f32>;
@group(0) @binding(4) var<storage, read_write> beta: array<f32>;
@group(0) @binding(5) var<storage, read_write> gate: array<f32>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = params.p[0];
    let h = wid.x * 64u + lid.x;
    if (h >= n) {
        return;
    }
    beta[h] = lob_sigmoid(raw[h]);
    let x = raw[n + h] + dt[h];
    gate[h] = lob_softplus(x) * ssm_a[h];
}
