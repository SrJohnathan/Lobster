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
// coalescido), em vez de blocos distantes de 144 bytes. O shader não faz
// divisão, recíproco, arredondamento nem conversão da ativação — os drivers
// Vulkan reescrevem contas de ponto flutuante com fast-math e erram por
// 1 ULP em empates `.5`.
//
// No CPU cada linha é uma cadeia sequencial de FMA sobre os blocos, na ordem
// das colunas: `soma = fma(soma_inteira_do_bloco, d_w * d_a, soma)`. Para
// manter paridade exata, a soma inteira de cada bloco é calculada em
// paralelo (é exata em f32, a ordem não importa) e o produto de escalas é
// arredondado em f32; só a cadeia de FMA fica serializada na thread 0 do
// grupo de trabalho, que percorre os blocos na ordem crescente, lendo os
// pares (soma, escala) de 8 em 8 para esconder a latência da memória de
// grupo.
//
// Um grupo de trabalho (32 threads) processa uma linha `wid.x` para o token
// `wid.y`. Cada rodada cobre 32 blocos (1088 bytes por linha): as 32 threads
// leem blocos consecutivos de 34 bytes da mesma linha (acesso coalescido) e a
// janela curta cabe no cache L1 dos grupos residentes — com 64 ou 128 blocos
// por rodada o conjunto de trabalho estourava o L1 e a leitura do peso caía
// para ~40% da banda da DRAM.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<u32>;
@group(0) @binding(2) var<storage, read_write> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

// Blocos preparados por rodada antes da cadeia de FMA: cada par guarda a
// soma inteira do bloco e o produto `d_w * d_a` já arredondado.
const TILE: u32 = 32u;
var<workgroup> pares: array<vec2<f32>, TILE>;

// Lê 4 bytes little-endian do peso a partir de um índice de byte
// possivelmente desalinhado. Contratos dos chamadores: os 4 bytes pertencem a
// um bloco válido e o buffer tem padding até o próximo múltiplo de 4.
fn read_u32_le(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    let lo = weight[word] >> shift;
    // Sem ramificação: com `shift == 0` a segunda metade é descartada (o
    // deslocamento usa `& 31` para não sair do intervalo definido em WGSL).
    let hi = select(weight[word + 1u] << ((32u - shift) & 31u), 0u, shift == 0u);
    return lo | hi;
}

// Lê 2 bytes little-endian (escala F16) dentro do buffer de peso.
fn read_u16_le(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    let lo = weight[word] >> shift;
    let hi = select((weight[word + 1u] << ((32u - shift) & 31u)) & 0xffffu, 0u, shift == 0u);
    return (lo | hi) & 0xffffu;
}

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

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = params.p[1];
    let cols = params.p[2];
    let batch = params.p[3];
    let row_bytes = params.p[4];
    let row = wid.x;
    let token = wid.y;
    if (row >= rows || token >= batch) {
        return;
    }
    let tid = lid.x;
    let chunks = cols / 32u;
    let row_offset = row * row_bytes;
    let input_base = token * chunks * 9u;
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
            let chunk = base + tid;
            let w_offset = row_offset + chunk * 34u;
            let d_w = f16_to_f32(read_u16_le(w_offset));
            let d_a = input[input_base + chunk].x;
            var block = 0.0;
            for (var k = 0u; k < 8u; k = k + 1u) {
                let w = read_u32_le(w_offset + 2u + k * 4u);
                block = block + dot(signed_bytes(w), input[input_base + chunks + k * chunks + chunk]);
            }
            pares[tid] = vec2<f32>(block, d_w * d_a);
        }
        workgroupBarrier();
        // Thread 0 refaz a cadeia sequencial na ordem das colunas, como no CPU.
        // Os pares (soma, escala) são lidos de 8 em 8 para esconder a latência
        // da memória de grupo; a ordem dos FMA não muda.
        if (tid == 0u) {
            var c = 0u;
            loop {
                if (c + 8u > tile) {
                    break;
                }
                let p0 = pares[c];
                let p1 = pares[c + 1u];
                let p2 = pares[c + 2u];
                let p3 = pares[c + 3u];
                let p4 = pares[c + 4u];
                let p5 = pares[c + 5u];
                let p6 = pares[c + 6u];
                let p7 = pares[c + 7u];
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
                if (c >= tile) {
                    break;
                }
                let pair = pares[c];
                acc = fma(pair.x, pair.y, acc);
                c = c + 1u;
            }
        }
        workgroupBarrier();
        base = base + tile;
    }
    if (tid == 0u) {
        output[token * rows + row] = acc;
    }
}
