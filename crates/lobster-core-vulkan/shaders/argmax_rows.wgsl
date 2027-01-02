// Argmax por linha em duas fases sobre uma matriz F32 `[linhas, colunas]`.
//
// Fase 0 (`p[3]=0`): grade `[blocos, linhas]`; cada grupo de 256 threads varre
// um trecho contíguo de `ceil(colunas/blocos)` valores da linha e grava o
// parcial `(índice, valor)` em F32 no tensor de parciais `[linhas*blocos, 2]`.
// Fase 1 (`p[3]=1`): grade `[linhas]`; cada grupo reduz os `blocos` parciais da
// linha e grava `(índice, valor)` em `[linhas, 2]`.
//
// A comparação não testa NaN explicitamente: comparações com NaN são falsas,
// então NaNs são ignorados naturalmente. Linha sem valores numéricos fica com
// índice `0xffffffff` (fora de qualquer vocabulário) e valor `-inf`, que o
// host rejeita. Mantém o menor índice em empates, igual ao argmax greedy.
// p[0]=linhas, p[1]=colunas, p[2]=blocos, p[3]=fase; slots: 0=entrada,
// 1=saída.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

var<workgroup> best_val: array<f32, 256>;
var<workgroup> best_idx: array<u32, 256>;
// Na fase 1 o índice já chega como F32 (válido até 2^24; inválido fica
// 2^32, que o host rejeita) e não passa por conversão para u32.
var<workgroup> reduce_val: array<f32, 256>;
var<workgroup> reduce_idx: array<f32, 256>;

// Verdadeiro se `(va, ia)` vence `(vb, ib)`: maior valor, menor índice no
// empate. NaN nunca vence porque todas as comparações com NaN são falsas.
fn better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    return va > vb || (va == vb && ia < ib);
}

// Verdadeiro se `(va, ia)` vence `(vb, ib)` com índices em F32.
fn better_f32(va: f32, ia: f32, vb: f32, ib: f32) -> bool {
    return va > vb || (va == vb && ia < ib);
}

// Reduz os `n` parciais em `src_base` para o thread 0 e grava `(índice,
// valor)` em `dst`.
fn reduce_and_store(src_base: u32, dst: u32, n: u32, lid: u32) {
    var value = bitcast<f32>(0xff800000u);
    var index = 4294967296.0;
    var i = lid;
    loop {
        if (i >= n) {
            break;
        }
        let pair = src_base + i * 2u;
        let v = source[pair + 1u];
        let idx = source[pair];
        if (better_f32(v, idx, value, index)) {
            value = v;
            index = idx;
        }
        i = i + 256u;
    }
    reduce_val[lid] = value;
    reduce_idx[lid] = index;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            let ov = reduce_val[lid + stride];
            let oi = reduce_idx[lid + stride];
            if (better_f32(ov, oi, reduce_val[lid], reduce_idx[lid])) {
                reduce_val[lid] = ov;
                reduce_idx[lid] = oi;
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        output[dst] = reduce_idx[0];
        output[dst + 1u] = reduce_val[0];
    }
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = params.p[0];
    let cols = params.p[1];
    let blocks = params.p[2];
    let mode = params.p[3];
    if (mode == 0u) {
        let row = wid.y;
        let block = wid.x;
        if (row >= rows || block >= blocks) {
            return;
        }
        let chunk = (cols + blocks - 1u) / blocks;
        let start = block * chunk;
        let end = min(start + chunk, cols);
        let base = row * cols;
        var value = bitcast<f32>(0xff800000u);
        var index = 0xffffffffu;
        var i = start + lid.x;
        loop {
            if (i >= end) {
                break;
            }
            let v = source[base + i];
            if (better(v, i, value, index)) {
                value = v;
                index = i;
            }
            i = i + 256u;
        }
        best_val[lid.x] = value;
        best_idx[lid.x] = index;
        workgroupBarrier();
        var stride = 128u;
        loop {
            if (stride == 0u) {
                break;
            }
            if (lid.x < stride) {
                let ov = best_val[lid.x + stride];
                let oi = best_idx[lid.x + stride];
                if (better(ov, oi, best_val[lid.x], best_idx[lid.x])) {
                    best_val[lid.x] = ov;
                    best_idx[lid.x] = oi;
                }
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (lid.x == 0u) {
            let pair = (row * blocks + block) * 2u;
            output[pair] = f32(best_idx[0]);
            output[pair + 1u] = best_val[0];
        }
    } else {
        let row = wid.x;
        if (row >= rows) {
            return;
        }
        reduce_and_store(row * blocks * 2u, row * 2u, blocks, lid.x);
    }
}
