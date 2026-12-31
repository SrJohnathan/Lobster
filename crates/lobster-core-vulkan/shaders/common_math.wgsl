// Módulo numérico determinístico dos shaders do Qwen4, incluído com
// `// include: common_math`. Espelha bit a bit `qwen4::math` do CPU:
// - `lob_div`/`lob_recip` corrigem o arredondamento de `/` do driver
//   (Markstein/Newton com FMA exato) e `lob_inv_sqrt` itera Newton sobre um
//   bit hack, sem depender do `sqrt` do driver;
// - `lob_exp` é o polinômio de Cephes grau 6, idêntico ao `exp_ps` AVX2;
// - `lob_log` reduz o intervalo para `[sqrt(1/2), sqrt(2)]` e usa a série
//   `2 * (u + u^3/3 + ... + u^11/11)` com `u = (m - 1) / (m + 1)`;
// - `lob_mul` força o arredondamento da multiplicação antes de uma soma: o
//   driver contrai `a*b + c` em FMA e o XOR com o zero de runtime
//   `params.p[15]` (reservado, sempre zero) impede a fusão.

fn lob_recip(x: f32) -> f32 {
    let y0 = 1.0 / x;
    let y1 = fma(fma(-y0, x, 1.0), y0, y0);
    return fma(fma(-y1, x, 1.0), y1, y1);
}

fn lob_div(a: f32, b: f32) -> f32 {
    let y = lob_recip(b);
    let q0 = a * y;
    let r = fma(-q0, b, a);
    return fma(r, y, q0);
}

fn lob_inv_sqrt(a: f32, zero: u32) -> f32 {
    // Newton sobre a aproximação por bit hack do recíproco de raiz quadrada:
    // determinística e idêntica no espelho Rust (`math::lob_inv_sqrt`),
    // operação por operação. Uma correção sobre o `sqrt` do driver não
    // reproduz o arredondamento IEEE de forma confiável (o sqrt do driver
    // pode errar por 1 ULP e o resíduo arredondado não recupera o bit
    // decisivo), então a escala das normas usa esta iteração nos dois lados.
    // `t` e `y` são materializados via XOR com o zero de runtime (`lob_mul`):
    // sem isso o driver contrai os produtos do passo de Newton no FMA e o
    // resultado diverge do espelho em ~1 ULP com frequência.
    var y = bitcast<f32>(0x5f3759dfu - (bitcast<u32>(a) >> 1u));
    for (var i = 0u; i < 3u; i = i + 1u) {
        let t = bitcast<f32>(bitcast<u32>((0.5 * a) * y) ^ zero);
        let term = fma(-t, y, 1.5);
        y = bitcast<f32>(bitcast<u32>(y * term) ^ zero);
    }
    return y;
}

fn lob_exp(x_in: f32) -> f32 {
    let x = clamp(x_in, -87.0, 88.0);
    let n = round(x * 1.4426950216293335);
    var r = fma(-n, 0.693145751953125, x);
    r = fma(-n, 1.428606765330187e-6, r);
    var p = 0.0013888889225199819;
    p = fma(p, r, 0.008333333767950535);
    p = fma(p, r, 0.0416666679084301);
    p = fma(p, r, 0.1666666716337204);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    let exponent = u32(i32(n) + 127);
    let pow2n = bitcast<f32>(exponent << 23u);
    return p * pow2n;
}

fn lob_log(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    var e = i32((bits >> 23u) & 0xffu) - 127;
    var m = bitcast<f32>((bits & 0x007fffffu) | 0x3f800000u);
    if (m > 1.4142135381698608) {
        m = m * 0.5;
        e = e + 1;
    }
    let u = lob_div(m - 1.0, m + 1.0);
    let u2 = u * u;
    var p = 0.09090909361839294;
    p = fma(p, u2, 0.1111111119389534);
    p = fma(p, u2, 0.1428571492433548);
    p = fma(p, u2, 0.20000000298023224);
    p = fma(p, u2, 0.3333333432674408);
    p = fma(p, u2, 1.0);
    let ln_m = 2.0 * (u * p);
    return fma(f32(e), 0.6931471824645996, ln_m);
}

fn lob_ln_1p(x: f32) -> f32 {
    return lob_log(1.0 + x);
}

fn lob_sigmoid(x: f32) -> f32 {
    return lob_recip(1.0 + lob_exp(-x));
}

fn lob_silu(x: f32) -> f32 {
    return x * lob_sigmoid(x);
}

fn lob_softplus(x: f32) -> f32 {
    if (x > 20.0) {
        return x;
    }
    return lob_log(1.0 + lob_exp(x));
}

fn lob_mul(a: f32, b: f32, zero: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a * b) ^ zero);
}

// Materializa `x` com um XOR no zero de runtime: barreira contra a
// reassociação de somas e cadeias de FMA pelo driver (fast-math), que erra
// por 1 ULP contra a ordem sequencial do CPU.
fn lob_bar(x: f32, zero: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ zero);
}
