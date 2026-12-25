//! Redimensionamento e patches do encoder visual Gemma 4.

use image::{RgbImage, imageops::FilterType};

use crate::VisionError;

use super::Config;

// A grade é alinhada ao bloco de pooling e limitada a 70–280 tokens visuais.
pub(super) fn target_size(w: u32, h: u32, align: usize) -> Result<(u32, u32), VisionError> {
    if w == 0 || h == 0 || align == 0 || align > 1024 {
        return Err(VisionError::Invalid("dimensões da imagem inválidas".into()));
    }
    let a = align as f64;
    let (w, h) = (f64::from(w), f64::from(h));
    let mut x = (w / a).round().max(1.0);
    let mut y = (h / a).round().max(1.0);
    if x * y > 280.0 {
        let scale = (w * h / (280.0 * a * a)).sqrt();
        x = (w / scale / a).floor().max(1.0);
        y = (h / scale / a).floor().max(1.0);
    } else if x * y < 70.0 {
        let scale = (70.0 * a * a / (w * h)).sqrt();
        x = (w * scale / a).ceil().max(1.0);
        y = (h * scale / a).ceil().max(1.0);
    }
    // Razões extremas precisam continuar dentro do orçamento de patches.
    while x * y > 280.0 {
        if x >= y && x > 1.0 {
            x -= 1.0;
        } else if y > 1.0 {
            y -= 1.0;
        } else {
            break;
        }
    }
    Ok(((x * a) as u32, (y * a) as u32))
}

// Produz linhas [patch, canal, y, x] na ordem da convolução GGML.
pub(super) fn patches(
    cfg: &Config,
    image: &RgbImage,
) -> Result<(Vec<f32>, usize, usize), VisionError> {
    let (w, h) = target_size(image.width(), image.height(), cfg.patch * cfg.merge)?;
    let resized = image::imageops::resize(image, w, h, FilterType::CatmullRom);
    let (gx, gy) = (w as usize / cfg.patch, h as usize / cfg.patch);
    let mut out = Vec::with_capacity(w as usize * h as usize * 3);
    for py in 0..gy {
        for px in 0..gx {
            for channel in 0..3 {
                for y in 0..cfg.patch {
                    for x in 0..cfg.patch {
                        let p = resized
                            .get_pixel((px * cfg.patch + x) as u32, (py * cfg.patch + y) as u32)
                            [channel];
                        let value = (f32::from(p) / 255.0 - cfg.mean[channel]) / cfg.std[channel];
                        out.push(2.0 * value - 1.0);
                    }
                }
            }
        }
    }
    Ok((out, gx, gy))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_is_aligned_and_bounded() {
        for (w, h) in [(1, 1), (1920, 1080), (1, 4000), (4000, 1)] {
            let (x, y) = target_size(w, h, 48).unwrap();
            assert_eq!(x % 48, 0);
            assert_eq!(y % 48, 0);
            assert!((x / 48) * (y / 48) <= 280);
        }
        assert!(target_size(0, 1, 48).is_err());
    }
}
