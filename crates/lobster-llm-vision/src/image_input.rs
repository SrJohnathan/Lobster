//! Redimensionamento, normalização e ordenação dos patches CLIP.

use image::{Rgb, RgbImage, imageops::FilterType};

use crate::{VisionError, config::Config};

/// Converte RGB intercalado em patches row-major com canais CHW.
pub(crate) fn patches(
    config: &Config,
    width: u32,
    height: u32,
    rgb: &[u8],
) -> Result<Vec<f32>, VisionError> {
    let image = RgbImage::from_raw(width, height, rgb.to_vec())
        .filter(|im| im.width() > 0 && im.height() > 0)
        .ok_or_else(|| VisionError::Invalid("dimensões RGB inválidas".into()))?;
    let size = config.size as u32;
    let scale = (f64::from(size) / f64::from(width)).min(f64::from(size) / f64::from(height));
    let w = ((f64::from(width) * scale).ceil() as u32).clamp(1, size);
    let h = ((f64::from(height) * scale).ceil() as u32).clamp(1, size);
    let resized = image::imageops::resize(&image, w, h, FilterType::CatmullRom);
    let mut square = RgbImage::from_pixel(size, size, Rgb([122, 116, 104]));
    let dx = (size - w).div_ceil(2);
    let dy = (size - h).div_ceil(2);
    image::imageops::replace(&mut square, &resized, i64::from(dx), i64::from(dy));
    let mut values = Vec::with_capacity(config.size * config.size * 3);
    let grid = config.size / config.patch;
    for py in 0..grid {
        for px in 0..grid {
            for channel in 0..3 {
                for y in 0..config.patch {
                    for x in 0..config.patch {
                        let pixel = square.get_pixel(
                            (px * config.patch + x) as u32,
                            (py * config.patch + y) as u32,
                        )[channel];
                        values.push(
                            (f32::from(pixel) / 255.0 - config.mean[channel]) / config.std[channel],
                        );
                    }
                }
            }
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_respeitam_canais_e_padding() {
        let config = Config {
            size: 4,
            patch: 2,
            width: 4,
            heads: 2,
            ff: 8,
            feature: 1,
            eps: 1e-5,
            mean: [0.0; 3],
            std: [1.0; 3],
            use_gelu: true,
        };
        let rgb = [255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0];
        let data = patches(&config, 2, 2, &rgb).expect("patches");
        assert_eq!(data.len(), 48);
        assert_eq!(&data[0..4], &[1.0; 4]);
        assert_eq!(&data[4..12], &[0.0; 8]);
        assert!(patches(&config, 2, 2, &[0; 3]).is_err());
    }
}
