use std::fmt;

/// Input validation failures from the scalar AATC reference quantizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AatcError {
    /// The values, bit allocations, and channel scales have different lengths.
    LengthMismatch,
    /// A channel uses more than the supported 16 bits.
    UnsupportedBitWidth,
    /// An active channel has a non-finite or non-positive calibration scale.
    InvalidScale,
    /// An input or reconstruction value is not finite.
    NonFiniteValue,
}

impl fmt::Display for AatcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch => f.write_str("AATC channel arrays have different lengths"),
            Self::UnsupportedBitWidth => {
                f.write_str("AATC supports between 0 and 16 bits per channel")
            }
            Self::InvalidScale => {
                f.write_str("active AATC channel scales must be finite and positive")
            }
            Self::NonFiniteValue => f.write_str("AATC values must be finite"),
        }
    }
}

impl std::error::Error for AatcError {}

/// Quantizes one token/group row using fixed per-channel calibration scales.
///
/// `bits` contains an allocation from 0 to 16 per channel; zero-bit channels
/// are reconstructed as zero. For active channels, `scales` must be finite
/// and positive. The returned signed integers are an unpacked reference
/// representation, not a persistent or packed cache format. The returned
/// `alpha` must be stored with the row and passed to [`dequantize_row`].
///
/// # Errors
/// Returns an error when channel lengths differ, a bit width is unsupported,
/// an active scale is invalid, or an input value is not finite.
pub fn quantize_row(
    values: &[f32],
    scales: &[f32],
    bits: &[u8],
) -> Result<(Vec<i16>, f32), AatcError> {
    validate_lengths(values.len(), scales.len(), bits.len())?;
    validate_inputs(values, scales, bits)?;

    let alpha = values
        .iter()
        .zip(scales)
        .zip(bits)
        .filter_map(|((&value, &scale), &width)| (width != 0).then_some((value / scale).abs()))
        .fold(0.0_f32, f32::max);
    if !alpha.is_finite() {
        return Err(AatcError::NonFiniteValue);
    }
    for (&scale, &width) in scales.iter().zip(bits).filter(|(_, width)| **width != 0) {
        let step = 2.0 * alpha * scale / (1_u32 << width) as f32;
        if !step.is_finite() || step <= 0.0 {
            return Err(AatcError::InvalidScale);
        }
    }

    let quantized = values
        .iter()
        .zip(scales)
        .zip(bits)
        .map(|((&value, &scale), &width)| quantize_channel(value, scale, width, alpha))
        .collect();
    Ok((quantized, alpha))
}

/// Reconstructs one token/group row from the scalar reference integers.
///
/// The `alpha` value must be the same row/group factor used by
/// [`quantize_row`]. Zero-bit channels reconstruct to zero.
///
/// # Errors
/// Returns an error for mismatched channel lengths, unsupported bit widths,
/// invalid active scales, or non-finite reconstruction values.
pub fn dequantize_row(
    quantized: &[i16],
    scales: &[f32],
    bits: &[u8],
    alpha: f32,
) -> Result<Vec<f32>, AatcError> {
    validate_lengths(quantized.len(), scales.len(), bits.len())?;
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(AatcError::NonFiniteValue);
    }
    validate_bits_and_scales(scales, bits)?;

    let reconstructed = quantized
        .iter()
        .zip(scales)
        .zip(bits)
        .map(|((&q, &scale), &width)| {
            if width == 0 {
                0.0
            } else {
                let step = 2.0 * alpha * scale / (1_u32 << width) as f32;
                f32::from(q) * step
            }
        })
        .collect::<Vec<_>>();
    if reconstructed.iter().any(|value| !value.is_finite()) {
        return Err(AatcError::NonFiniteValue);
    }
    Ok(reconstructed)
}

fn validate_lengths(values: usize, scales: usize, bits: usize) -> Result<(), AatcError> {
    if values != scales || values != bits {
        return Err(AatcError::LengthMismatch);
    }
    Ok(())
}

fn validate_inputs(values: &[f32], scales: &[f32], bits: &[u8]) -> Result<(), AatcError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(AatcError::NonFiniteValue);
    }
    validate_bits_and_scales(scales, bits)
}

fn validate_bits_and_scales(scales: &[f32], bits: &[u8]) -> Result<(), AatcError> {
    if bits.iter().any(|&width| width > 16) {
        return Err(AatcError::UnsupportedBitWidth);
    }
    if scales
        .iter()
        .zip(bits)
        .any(|(&scale, &width)| width != 0 && (!scale.is_finite() || scale <= 0.0))
    {
        return Err(AatcError::InvalidScale);
    }
    Ok(())
}

fn quantize_channel(value: f32, scale: f32, width: u8, alpha: f32) -> i16 {
    if width == 0 || alpha == 0.0 {
        return 0;
    }
    let levels = 1_i32 << (width - 1);
    let step = 2.0 * alpha * scale / (1_u32 << width) as f32;
    (value / step)
        .round()
        .clamp(-(levels as f32), (levels - 1) as f32) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_respects_channel_steps_and_saturation() {
        let input = [-2.0, -0.5, 0.0, 0.5, 2.0];
        let scales = [1.0; 5];
        let bits = [4; 5];
        let (encoded, alpha) = quantize_row(&input, &scales, &bits).unwrap();
        let output = dequantize_row(&encoded, &scales, &bits, alpha).unwrap();

        assert_eq!(encoded[0], -8);
        assert_eq!(encoded[4], 7);
        for (&actual, &expected) in output.iter().zip(&input) {
            assert!((actual - expected).abs() <= 0.25);
        }
    }

    #[test]
    fn zero_bit_channels_reconstruct_as_zero() {
        let (encoded, alpha) = quantize_row(&[1.0, -2.0], &[f32::NAN, 1.0], &[0, 2]).unwrap();
        let output = dequantize_row(&encoded, &[f32::NAN, 1.0], &[0, 2], alpha).unwrap();

        assert_eq!(output[0], 0.0);
        assert_eq!(output[1], -2.0);
    }

    #[test]
    fn rejects_invalid_lengths_bits_and_values() {
        assert_eq!(
            quantize_row(&[1.0], &[], &[2]),
            Err(AatcError::LengthMismatch)
        );
        assert_eq!(
            quantize_row(&[1.0], &[1.0], &[17]),
            Err(AatcError::UnsupportedBitWidth)
        );
        assert_eq!(
            quantize_row(&[1.0], &[0.0], &[2]),
            Err(AatcError::InvalidScale)
        );
        assert_eq!(
            quantize_row(&[f32::INFINITY], &[1.0], &[2]),
            Err(AatcError::NonFiniteValue)
        );
        assert_eq!(
            quantize_row(&[f32::MAX], &[f32::MIN_POSITIVE], &[16]),
            Err(AatcError::NonFiniteValue)
        );
        assert_eq!(
            quantize_row(&[f32::from_bits(1)], &[1.0], &[16]),
            Err(AatcError::InvalidScale)
        );
    }
}
