// Dispersao de K/V do lote para o cache residente.
// Fonte densa [batch, n_kv, head_dim] -> destino [n_kv, capacity, head_dim]
// nas posicoes position..position+batch. Um workgroup por linha
// (token, cabeca) copia a linha inteira de K e de V; substitui centenas de
// regioes de vkCmdCopyBuffer por um unico despacho de computacao.
// p[0]=batch*n_kv (linhas), p[1]=n_kv, p[2]=head_dim, p[3]=capacity,
// p[4]=position.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> k_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_dst: array<f32>;
@group(0) @binding(3) var<storage, read> v_src: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_dst: array<f32>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_kv = params.p[1];
    let head_dim = params.p[2];
    let capacity = params.p[3];
    let position = params.p[4];
    let row = wid.x;
    let t = row / n_kv;
    let h = row % n_kv;
    let src_base = row * head_dim;
    let dst_base = (h * capacity + position + t) * head_dim;
    var j = lid.x;
    loop {
        if (j >= head_dim) {
            break;
        }
        k_dst[dst_base + j] = k_src[src_base + j];
        v_dst[dst_base + j] = v_src[src_base + j];
        j = j + 64u;
    }
}
