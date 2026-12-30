// Produto matriz-vetor com peso Q8_0 espelhando bit a bit os kernels do CPU
// (`Packed::dot`/`dot_vnni`/`dot_avx2` e o bruto `q8_0_kernel::dot`, ambos
// seriais por bloco), para qualquer número de linhas.
//
// A ativação chega já quantizada pelo host (mesmo `q8_0::quantize_row` do
// crate de quantização, que o CPU usa como referência) e convertida para
// f32: cada bloco ocupa 9 `vec4<f32>`, sendo o primeiro `(d_a, 0, 0, 0)` e os
// oito seguintes os 32 quants inteiros em f32. Assim o shader não faz
// divisão, recíproco, arredondamento nem conversão da ativação — os drivers
// Vulkan reescrevem contas de ponto flutuante com fast-math e erram por
// 1 ULP em empates `.5`.
//
// No CPU cada linha é uma cadeia sequencial de FMA sobre os blocos, na ordem
// das colunas: `soma = fma(soma_inteira_do_bloco, d_w * d_a, soma)`. Para
// manter paridade exata, a soma inteira de cada bloco é calculada em
// paralelo (é exata em f32, a ordem não importa) e o produto de escalas é
// arredondado em f32; só a cadeia de FMA fica serializada na thread 0 do
// grupo de trabalho, que percorre os blocos na ordem crescente.
//
// Um grupo de trabalho (32 threads) processa uma linha `wid.x` para o token
// `wid.y`. As 32 threads leem blocos consecutivos de 34 bytes da mesma linha
// (acesso coalescido, como no kernel `mat_mul_quant`), diferente de uma
// thread por linha, que lia linhas distantes e desperdiçava banda.

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read_write> weight: array<u32>;
@group(0) @binding(2) var<storage, read_write> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

// Blocos preparados por rodada antes da cadeia de FMA. `soma_blocos` guarda
// a soma inteira do bloco e `escalas` o produto `d_w * d_a` já arredondado.
const TILE: u32 = 128u;
var<workgroup> soma_blocos: array<f32, TILE>;
var<workgroup> escalas: array<f32, TILE>;

// Lê 4 bytes little-endian do peso a partir de um índice de byte
// possivelmente desalinhado. Contratos dos chamadores: os 4 bytes pertencem a
// um bloco válido e o buffer tem padding até o próximo múltiplo de 4.
fn read_u32_le(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift == 0u) {
        return weight[word];
    }
    return (weight[word] >> shift) | (weight[word + 1u] << (32u - shift));
}

// Lê 2 bytes little-endian (escala F16) dentro do buffer de peso.
fn read_u16_le(byte_index: u32) -> u32 {
    let word = byte_index >> 2u;
    let shift = (byte_index & 3u) * 8u;
    if (shift <= 16u) {
        return (weight[word] >> shift) & 0xffffu;
    }
    return ((weight[word] >> shift) | (weight[word + 1u] << (32u - shift))) & 0xffffu;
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
        // Cada thread prepara blocos `tid`, `tid + 32`, ... da rodada.
        var local = tid;
        loop {
            if (local >= tile) {
                break;
            }
            let chunk = base + local;
            let w_offset = row_offset + chunk * 34u;
            let d_w = f16_to_f32(read_u16_le(w_offset));
            let in_block = input_base + chunk * 9u;
            let d_a = input[in_block].x;
            var block = 0.0;
            for (var k = 0u; k < 8u; k = k + 1u) {
                let w = read_u32_le(w_offset + 2u + k * 4u);
                block = block + dot(signed_bytes(w), input[in_block + 1u + k]);
            }
            soma_blocos[local] = block;
            escalas[local] = d_w * d_a;
            local = local + 32u;
        }
        workgroupBarrier();
        // Thread 0 refaz a cadeia sequencial na ordem das colunas, como no CPU.
        if (tid == 0u) {
            for (var c = 0u; c < tile; c = c + 1u) {
                acc = fma(soma_blocos[c], escalas[c], acc);
            }
        }
        workgroupBarrier();
        base = base + tile;
    }
    if (tid == 0u) {
        output[token * rows + row] = acc;
    }
}
