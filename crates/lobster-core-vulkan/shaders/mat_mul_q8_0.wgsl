// Produto matriz-vetor com peso Q8_0 espelhando bit a bit os kernels do CPU
// (`Packed::dot`/`dot_vnni`/`dot_avx2` e o bruto `q8_0_kernel::dot`, ambos
// seriais por bloco), para qualquer número de linhas.
//
// A ativação chega quantizada (pelo host em `ops_product.rs`, ou pelo shader
// `quantize_q8_0` no plano) e convertida para f32: cada bloco ocupa 9
// `vec4<f32>`, o primeiro com a escala `(d_a, 0, 0, 0)` e os oito seguintes
// com os 32 quants inteiros em f32. O layout é transposto por palavra: por
// token, `input[base + chunk]` é a escala do bloco `chunk` e
// `input[base + chunks + k*chunks + chunk]` é a palavra `k` (4 quants). Assim
// as 32 threads do grupo leem `vec4` consecutivos do mesmo token (acesso
// coalescido), em vez de blocos distantes de 144 bytes.
//
// O peso chega no layout de planos (`q8_0_layout` no host): por linha, para
// cada palavra `k` os `chunks` valores ficam contíguos (`weight[base + k*chunks
// + chunk]`), e as escalas F16 ocupam o plano final com duas por palavra de 32
// bits. Com isso as 32 threads leem 32 palavras consecutivas (128 bytes) por
// instrução, em vez de palavras a 34 bytes de distância do layout bruto. O
// shader não faz divisão, recíproco, arredondamento nem conversão da ativação
// — os drivers Vulkan reescrevem contas de ponto flutuante com fast-math e
// erram por 1 ULP em empates `.5`.
//
// No CPU cada linha é uma cadeia sequencial de FMA sobre os blocos, na ordem
// das colunas: `soma = fma(soma_inteira_do_bloco, d_w * d_a, soma)`. Para
// manter paridade exata, a soma inteira de cada bloco é calculada em
// paralelo (é exata em f32, a ordem não importa) e o produto de escalas é
// arredondado em f32; só a cadeia de FMA fica serializada na thread 0 do
// grupo de trabalho, que percorre os blocos na ordem crescente, lendo os
// pares (soma, escala) de 8 em 8 para esconder a latência da memória de
// grupo. As oito palavras do bloco são carregadas antes das somas: a
// latência da memória global fica atrás de uma única ida e volta em vez de
// oito encadeadas (a soma de cada palavra é inteira e exata, então a ordem
// das somas não altera o resultado).
//
// Com `p[5] = 1` (colunas com mais de 8 blocos) um grupo de trabalho (32
// threads) processa uma linha `wid.x` para o token `wid.y`, em rodadas de 32
// blocos. Com `p[5] = 4` (até 8 blocos por linha, ex.: `hc` `up`
// `[8192, 256]`) o grupo processa quatro linhas, oito raias por linha, de
// modo que todas as threads trabalham e a grade tem quatro vezes menos
// grupos.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<u32>;
@group(0) @binding(2) var<storage, read_write> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

// Blocos preparados por rodada antes da cadeia de FMA: cada par guarda a
// soma inteira do bloco e o produto `d_w * d_a` já arredondado. No caminho de
// quatro linhas, cada linha usa oito posições (`local_row * 8 + chunk`).
const TILE: u32 = 32u;
var<workgroup> pares: array<vec2<f32>, TILE>;

// Converte um padrão binary16 (bits em u32) para f32, incluindo subnormais,
// infinito e NaN, sem depender da extensão shader-f16.
fn f16_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    var exp = (h >> 10u) & 0x1fu;
    var mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        var e = 113u;
        loop {
            mant = mant << 1u;
            e = e - 1u;
            if ((mant & 0x400u) != 0u) {
                break;
            }
        }
        mant = mant & 0x3ffu;
        return bitcast<f32>(sign | (e << 23u) | (mant << 13u));
    }
    if (exp == 31u) {
        return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

// Quatro bytes com sinal (-128..=127) convertidos para f32. A soma dos
// produtos de dois vetores assim é inteira e exata em f32 (cabe em 2^24).
fn signed_bytes(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((i32(word & 0xffu) ^ 128) - 128),
        f32((i32((word >> 8u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 16u) & 0xffu) ^ 128) - 128),
        f32((i32((word >> 24u) & 0xffu) ^ 128) - 128),
    );
}

// Soma inteira do bloco `chunk` da linha `row` com as oito palavras já em voo.
fn block_sum(
    row_words: u32,
    scales_base: u32,
    input_base: u32,
    chunks: u32,
    chunk: u32,
) -> vec2<f32> {
    let w0 = weight[row_words + chunk];
    let w1 = weight[row_words + chunks + chunk];
    let w2 = weight[row_words + 2u * chunks + chunk];
    let w3 = weight[row_words + 3u * chunks + chunk];
    let w4 = weight[row_words + 4u * chunks + chunk];
    let w5 = weight[row_words + 5u * chunks + chunk];
    let w6 = weight[row_words + 6u * chunks + chunk];
    let w7 = weight[row_words + 7u * chunks + chunk];
    let x0 = input[input_base + chunks + chunk];
    let x1 = input[input_base + 2u * chunks + chunk];
    let x2 = input[input_base + 3u * chunks + chunk];
    let x3 = input[input_base + 4u * chunks + chunk];
    let x4 = input[input_base + 5u * chunks + chunk];
    let x5 = input[input_base + 6u * chunks + chunk];
    let x6 = input[input_base + 7u * chunks + chunk];
    let x7 = input[input_base + 8u * chunks + chunk];
    let scale_word = weight[scales_base + (chunk >> 1u)];
    let scale_bits = select(
        (scale_word >> 16u) & 0xffffu,
        scale_word & 0xffffu,
        (chunk & 1u) == 0u,
    );
    let d_w = f16_to_f32(scale_bits);
    let d_a = input[input_base + chunk].x;
    var block = dot(signed_bytes(w0), x0);
    block = block + dot(signed_bytes(w1), x1);
    block = block + dot(signed_bytes(w2), x2);
    block = block + dot(signed_bytes(w3), x3);
    block = block + dot(signed_bytes(w4), x4);
    block = block + dot(signed_bytes(w5), x5);
    block = block + dot(signed_bytes(w6), x6);
    block = block + dot(signed_bytes(w7), x7);
    return vec2<f32>(block, d_w * d_a);
}

// Cadeia de FMA sobre os pares `pares[first .. first + count]` na ordem,
// continuando do acumulador `acc`.
fn chain(pares_first: u32, count: u32, acc_in: f32) -> f32 {
    var acc = acc_in;
    var c = 0u;
    loop {
        if (c + 8u > count) {
            break;
        }
        let p0 = pares[pares_first + c];
        let p1 = pares[pares_first + c + 1u];
        let p2 = pares[pares_first + c + 2u];
        let p3 = pares[pares_first + c + 3u];
        let p4 = pares[pares_first + c + 4u];
        let p5 = pares[pares_first + c + 5u];
        let p6 = pares[pares_first + c + 6u];
        let p7 = pares[pares_first + c + 7u];
        acc = fma(p0.x, p0.y, acc);
        acc = fma(p1.x, p1.y, acc);
        acc = fma(p2.x, p2.y, acc);
        acc = fma(p3.x, p3.y, acc);
        acc = fma(p4.x, p4.y, acc);
        acc = fma(p5.x, p5.y, acc);
        acc = fma(p6.x, p6.y, acc);
        acc = fma(p7.x, p7.y, acc);
        c = c + 8u;
    }
    loop {
        if (c >= count) {
            break;
        }
        let pair = pares[pares_first + c];
        acc = fma(pair.x, pair.y, acc);
        c = c + 1u;
    }
    return acc;
}

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = params.p[1];
    let cols = params.p[2];
    let batch = params.p[3];
    let row_bytes = params.p[4];
    let per_group = params.p[5];
    let token = wid.y;
    if (token >= batch) {
        return;
    }
    let tid = lid.x;
    let chunks = cols / 32u;
    let input_base = token * chunks * 9u;
    if (per_group == 4u) {
        // Colunas curtas: quatro linhas por grupo, oito raias por linha.
        let local_row = tid / 8u;
        let lane = tid % 8u;
        let row = wid.x * 4u + local_row;
        var pair = vec2<f32>(0.0, 0.0);
        if (row < rows && lane < chunks) {
            let row_words = row * (row_bytes >> 2u);
            let scales_base = row_words + chunks * 8u;
            pair = block_sum(row_words, scales_base, input_base, chunks, lane);
        }
        pares[tid] = pair;
        workgroupBarrier();
        if (lane == 0u && row < rows) {
            output[token * rows + row] = chain(local_row * 8u, chunks, 0.0);
        }
        return;
    }
    let row = wid.x;
    if (row >= rows) {
        return;
    }
    // Plano de palavras: 8 planos de `chunks` palavras; plano de escalas em
    // seguida, com duas escalas F16 por palavra de 32 bits.
    let row_words = row * (row_bytes >> 2u);
    let scales_base = row_words + chunks * 8u;
    // Cadeia serial por bloco em todas as linhas, em qualquer número de
    // linhas: mesma ordem do kernel empacotado 8x8 do CPU e do bruto.
    var acc = 0.0;
    var base = 0u;
    loop {
        if (base >= chunks) {
            break;
        }
        let tile = min(TILE, chunks - base);
        // Cada thread prepara o bloco `tid` da rodada (chunks > 32 repete a
        // rodada na próxima iteração).
        if (tid < tile) {
            pares[tid] = block_sum(row_words, scales_base, input_base, chunks, base + tid);
        }
        workgroupBarrier();
        // Thread 0 refaz a cadeia sequencial na ordem das colunas, como no CPU.
        if (tid == 0u) {
            acc = chain(0u, tile, acc);
        }
        workgroupBarrier();
        base = base + tile;
    }
    if (tid == 0u) {
        output[token * rows + row] = acc;
    }
}
