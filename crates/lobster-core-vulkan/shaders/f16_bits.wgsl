// Conversões F16 <-> F32 em operações inteiras (sem a extensão shader-f16),
// incluídas com `// include: f16_bits`. Espelham `F16::from_f32`/`to_f32` do
// crate de quantização, com arredondamento ao par (RNE) na ida e suporte a
// subnormais, infinito e NaN na volta.

// Converte f32 para o padrão binary16 com arredondamento ao par (RNE).
fn f32_to_f16_bits(x: f32) -> u32 {
    let bits = bitcast<u32>(x);
    let sign = (bits >> 16u) & 0x8000u;
    let exp = (bits >> 23u) & 0xffu;
    let mant = bits & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0u) {
            return sign | 0x7c00u;
        }
        return sign | 0x7e00u;
    }
    let e = i32(exp) - 127 + 15;
    if (e >= 31) {
        return sign | 0x7c00u;
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        // Subnormal: desloca a mantissa com o bit implícito e arredonda.
        let shift = u32(1 - e) + 13u;
        let full = mant | 0x800000u;
        let q = full >> shift;
        let rem = full & ((1u << shift) - 1u);
        let half = 1u << (shift - 1u);
        var r = q;
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            r = r + 1u;
        }
        return sign | r;
    }
    let q = mant >> 13u;
    let rem = mant & 0x1fffu;
    var r = q;
    var ee = e;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        r = r + 1u;
        if (r == 0x400u) {
            r = 0u;
            ee = ee + 1;
        }
    }
    if (ee >= 31) {
        return sign | 0x7c00u;
    }
    return sign | (u32(ee) << 10u) | r;
}

// Converte binary16 (bits em u32) para f32, incluindo subnormais, infinito e
// NaN, sem depender da extensão shader-f16.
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
