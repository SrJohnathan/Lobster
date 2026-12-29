// Soma e escala elemento a elemento.
// p[0]=n, p[1]=escala (bits f32), p[2]=modo:
//   0: output = a + b; 1: output = a * escala; 2: output = (a + b) * escala.
// No modo 1 o binding b aponta para o buffer fictício e nao e lido.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let n = params.p[0];
    if (index >= n) {
        return;
    }
    let mode = params.p[2];
    let scalar = bitcast<f32>(params.p[1]);
    if (mode == 1u) {
        output[index] = a[index] * scalar;
        return;
    }
    let sum = a[index] + b[index];
    if (mode == 0u) {
        output[index] = sum;
    } else {
        output[index] = sum * scalar;
    }
}
