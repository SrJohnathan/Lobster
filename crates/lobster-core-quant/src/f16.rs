//! Ponto flutuante de 16 bits (IEEE 754 binary16) em Rust puro.
//!
//! Implementação própria de conversão para F32 com arredondamento para o mais
//! próximo (empate para par), incluindo subnormais, infinitos e NaN. Serve de
//! armazenamento para pesos e ativações F16 enquanto o tipo nativo não é
//! estável no Rust.

/// Valor armazenado em IEEE 754 binary16.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct F16(u16);

impl F16 {
    /// Zero positivo.
    pub const ZERO: Self = Self(0);

    /// Cria um F16 a partir dos bits brutos.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Retorna os bits brutos do valor.
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Converte um `f32` para `F16`, arredondando para o mais próximo (empate para par).
    ///
    /// Valores acima da faixa viram infinito; valores muito pequenos viram zero
    /// com o sinal preservado; NaN é preservado com payload não nulo.
    #[must_use]
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xFF) as i32;
        let mantissa = bits & 0x007F_FFFF;

        if exponent == 0xFF {
            // Infinito ou NaN: mantém o sinal e garante payload não nulo para NaN.
            if mantissa == 0 {
                return Self(sign | 0x7C00);
            }
            let payload = ((mantissa >> 13) as u16) | 0x0200;
            return Self(sign | 0x7C00 | payload);
        }

        let half_exp = exponent - 127 + 15;
        if half_exp >= 0x1F {
            return Self(sign | 0x7C00);
        }
        if half_exp <= 0 {
            if half_exp < -10 {
                return Self(sign);
            }
            let mant = mantissa | 0x0080_0000;
            let shift = (14 - half_exp) as u32;
            let mut half_mant = (mant >> shift) as u16;
            if should_round_up(mant, shift, u32::from(half_mant)) {
                half_mant += 1;
            }
            return Self(sign | half_mant);
        }

        let mut half_mant = (mantissa >> 13) as u16;
        let mut result_exp = half_exp as u16;
        if should_round_up(mantissa, 13, u32::from(half_mant)) {
            half_mant += 1;
            if half_mant == 0x0400 {
                half_mant = 0;
                result_exp += 1;
                if result_exp >= 0x1F {
                    return Self(sign | 0x7C00);
                }
            }
        }
        Self(sign | (result_exp << 10) | half_mant)
    }

    /// Converte o valor para `f32` (conversão exata).
    #[must_use]
    #[inline]
    pub fn to_f32(self) -> f32 {
        let sign = u32::from(self.0 & 0x8000) << 16;
        let exponent = u32::from((self.0 >> 10) & 0x1F);
        let mantissa = u32::from(self.0 & 0x03FF);

        if exponent == 0 {
            if mantissa == 0 {
                return f32::from_bits(sign);
            }
            // Subnormal: normaliza até o bit implícito ficar em 0x0400.
            let mut exp32 = 113u32;
            let mut mant = mantissa;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                exp32 -= 1;
            }
            mant &= 0x03FF;
            return f32::from_bits(sign | (exp32 << 23) | (mant << 13));
        }
        if exponent == 0x1F {
            return f32::from_bits(sign | 0x7F80_0000 | (mantissa << 13));
        }
        f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13))
    }
}

/// Decide se a mantida deve ser incrementada no arredondamento para o mais próximo.
///
/// `shift` é a quantidade de bits descartados do valor normalizado `mantissa`
/// (que inclui o bit implícito quando aplicável); empates arredondam para par.
fn should_round_up(mantissa: u32, shift: u32, kept: u32) -> bool {
    let remainder_mask = (1u32 << shift) - 1;
    let remainder = mantissa & remainder_mask;
    let halfway = 1u32 << (shift - 1);
    remainder > halfway || (remainder == halfway && (kept & 1) == 1)
}

impl From<f32> for F16 {
    fn from(value: f32) -> Self {
        Self::from_f32(value)
    }
}

impl From<F16> for f32 {
    fn from(value: F16) -> Self {
        value.to_f32()
    }
}
