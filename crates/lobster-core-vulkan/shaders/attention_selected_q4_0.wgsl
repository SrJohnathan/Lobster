// Atenção GQA sobre as células selecionadas pelo indexador QSA, lendo K/V
// diretamente do cache q4_0 do dispositivo (blocos de 32 valores / 18 bytes).
// Espelha `qsa::attention::selected` no caminho AVX2/FMA do CPU:
// - produtos escalares com oito acumuladores FMA e soma horizontal na ordem
//   do `hsum_ps` (fora do múltiplo de 8, soma linear escalar com `lob_mul`);
// - softmax estável com `lob_exp`/`lob_recip` (o mesmo de `math::softmax`);
// - saída acumulada por dimensão com `fma(peso, valor, acc)` na ordem das
//   células selecionadas.
// Um grupo de trabalho (256 threads) por cabeça; as pontuações ficam em
// memória compartilhada (até `MAX_CELLS` células: `top_k` + cauda incompleta).
// p[0]=n_heads, p[1]=n_kv, p[2]=head_dim, p[3]=capacity, p[4]=n_cells,
// p[5]=scale (bits f32), p[6]=modo (0 = células em `cells`; 1 = prefixo
// `0..n_cells`, quando todos os blocos completos cabem no topo do indexador e
// a seleção é a identidade — `cells` não é lido).
// slots: 0=query [n_heads, head_dim], 1=keys q4_0, 2=values q4_0,
// 3=cells [n_cells] u32, 4=output [n_heads, head_dim].

// include: common_math
// include: f16_bits

const MAX_CELLS: u32 = 2112u;
const THREADS: u32 = 256u;

struct Params {
    p: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read_write> params: Params;
@group(0) @binding(1) var<storage, read> query: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<u32>;
@group(0) @binding(3) var<storage, read> values: array<u32>;
@group(0) @binding(4) var<storage, read> cells: array<u32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

var<workgroup> scores: array<f32, 2112>;

// Lê o byte `index` do buffer q4_0 empacotado em palavras u32 (little-endian).
fn key_byte(index: u32) -> u32 {
    return (keys[index >> 2u] >> ((index & 3u) * 8u)) & 0xffu;
}

fn value_byte(index: u32) -> u32 {
    return (values[index >> 2u] >> ((index & 3u) * 8u)) & 0xffu;
}

// Desquantiza a dimensão `d` da linha `row_byte` (início da linha em bytes).
// O produto `(nib - 8) * d` passa por `lob_mul` para o driver não reordenar a
// multiplicação dentro do FMA do produto escalar (erraria por 1 ULP).
fn dequant_key(row_byte: u32, d: u32, zero: u32) -> f32 {
    let block = d >> 5u;
    let lane = d & 31u;
    let base = row_byte + block * 18u;
    let dval = f16_to_f32(key_byte(base) | (key_byte(base + 1u) << 8u));
    let byte = key_byte(base + 2u + (lane & 15u));
    let nib = select((byte >> 4u) & 0xfu, byte & 0xfu, lane < 16u);
    return lob_mul(f32(nib) - 8.0, dval, zero);
}

fn dequant_value(row_byte: u32, d: u32, zero: u32) -> f32 {
    let block = d >> 5u;
    let lane = d & 31u;
    let base = row_byte + block * 18u;
    let dval = f16_to_f32(value_byte(base) | (value_byte(base + 1u) << 8u));
    let byte = value_byte(base + 2u + (lane & 15u));
    let nib = select((byte >> 4u) & 0xfu, byte & 0xfu, lane < 16u);
    return lob_mul(f32(nib) - 8.0, dval, zero);
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_heads = params.p[0];
    let n_kv = params.p[1];
    let head_dim = params.p[2];
    let capacity = params.p[3];
    let n_cells = params.p[4];
    let scale = bitcast<f32>(params.p[5]);
    let prefix = params.p[6] != 0u;
    let head = wid.x;
    if (head >= n_heads || n_cells == 0u || n_cells > MAX_CELLS) {
        return;
    }
    let tid = lid.x;
    let group = n_heads / n_kv;
    let kv = head / group;
    let row_bytes = (head_dim / 32u) * 18u;
    let kv_base = kv * capacity * row_bytes;
    let q_base = head * head_dim;
    let zero = params.p[15];

    // Fase 1: pontuações das células selecionadas.
    var slot = tid;
    loop {
        if (slot >= n_cells) {
            break;
        }
        let cell = select(cells[slot], slot, prefix);
        let row = kv_base + cell * row_bytes;
        var dot = 0.0;
        if (head_dim % 8u == 0u) {
            var a0 = 0.0;
            var a1 = 0.0;
            var a2 = 0.0;
            var a3 = 0.0;
            var a4 = 0.0;
            var a5 = 0.0;
            var a6 = 0.0;
            var a7 = 0.0;
            var d = 0u;
            loop {
                if (d + 8u > head_dim) {
                    break;
                }
                // O XOR com o zero de runtime materializa cada acumulador:
                // sem a barreira o driver reassocia as cadeias de FMA
                // (fast-math) e o resultado difere do CPU por 1 ULP.
                a0 = lob_bar(fma(query[q_base + d], dequant_key(row, d, zero), a0), zero);
                a1 = lob_bar(fma(query[q_base + d + 1u], dequant_key(row, d + 1u, zero), a1), zero);
                a2 = lob_bar(fma(query[q_base + d + 2u], dequant_key(row, d + 2u, zero), a2), zero);
                a3 = lob_bar(fma(query[q_base + d + 3u], dequant_key(row, d + 3u, zero), a3), zero);
                a4 = lob_bar(fma(query[q_base + d + 4u], dequant_key(row, d + 4u, zero), a4), zero);
                a5 = lob_bar(fma(query[q_base + d + 5u], dequant_key(row, d + 5u, zero), a5), zero);
                a6 = lob_bar(fma(query[q_base + d + 6u], dequant_key(row, d + 6u, zero), a6), zero);
                a7 = lob_bar(fma(query[q_base + d + 7u], dequant_key(row, d + 7u, zero), a7), zero);
                d = d + 8u;
            }
            let h0 = lob_bar(a0 + a4, zero);
            let h1 = lob_bar(a1 + a5, zero);
            let h2 = lob_bar(a2 + a6, zero);
            let h3 = lob_bar(a3 + a7, zero);
            let s02 = lob_bar(h0 + h2, zero);
            let s13 = lob_bar(h1 + h3, zero);
            dot = lob_bar(s02 + s13, zero);
        } else {
            for (var d = 0u; d < head_dim; d = d + 1u) {
                dot = lob_bar(dot + lob_mul(query[q_base + d], dequant_key(row, d, zero), zero), zero);
            }
        }
        scores[slot] = dot * scale;
        slot = slot + THREADS;
    }
    workgroupBarrier();

    // Fase 2: softmax estável, sequencial na thread 0.
    if (tid == 0u) {
        var m = bitcast<f32>(0xff800000u);
        for (var s = 0u; s < n_cells; s = s + 1u) {
            m = max(m, scores[s]);
        }
        var sum = 0.0;
        for (var s = 0u; s < n_cells; s = s + 1u) {
            let w = lob_exp(scores[s] - m);
            scores[s] = w;
            sum = lob_bar(sum + w, zero);
        }
        let inv = lob_recip(sum);
        for (var s = 0u; s < n_cells; s = s + 1u) {
            scores[s] = scores[s] * inv;
        }
    }
    workgroupBarrier();

    // Fase 3: saída por dimensão, acumulando na ordem das células.
    var d = tid;
    loop {
        if (d >= head_dim) {
            break;
        }
        var acc = 0.0;
        for (var s = 0u; s < n_cells; s = s + 1u) {
            let cell = select(cells[s], s, prefix);
            let row = kv_base + cell * row_bytes;
            acc = lob_bar(fma(scores[s], dequant_value(row, d, zero), acc), zero);
        }
        output[q_base + d] = acc;
        d = d + THREADS;
    }
}
