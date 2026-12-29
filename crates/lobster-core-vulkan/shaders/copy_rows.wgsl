// Copia linhas com passo entre origem e destino, em palavras de 32 bits.
// p[0]=palavras por linha, p[1]=linhas, p[2]=passo da origem em palavras,
// p[3]=deslocamento da origem em palavras, p[4]=deslocamento do destino.
// Linha r, coluna c: dst[dst_offset + r*row_words + c] = src[src_offset + r*stride + c].

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_words = params.p[0];
    let rows = params.p[1];
    let index = gid.x;
    if (index >= rows * row_words) {
        return;
    }
    let row = index / row_words;
    let col = index % row_words;
    dst[params.p[4] + index] = src[params.p[3] + row * params.p[2] + col];
}
