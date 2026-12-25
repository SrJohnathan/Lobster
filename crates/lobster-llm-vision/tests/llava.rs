//! Encoder LLaVA completo com um mmproj GGUF sintético.

#[allow(dead_code)]
#[path = "common/builder.rs"]
mod builder;

use builder::{ModelBuilder, write_temp};
use lobster_core_cpu::CpuBackend;
use lobster_core_tensor::F16;
use lobster_llm_vision::LlavaVision;

/// Adiciona um tensor F32 com valores determinísticos.
fn tensor(builder: ModelBuilder, name: &str, dims: &[u64], bias: f32) -> ModelBuilder {
    let count = dims.iter().product::<u64>() as usize;
    let values = (0..count).map(|i| bias + ((i * 7 + 3) % 19) as f32 / 40.0);
    if dims.len() > 1 {
        let bytes: Vec<u8> = values
            .flat_map(|v| F16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        builder.tensor(name, dims, 1, &bytes)
    } else {
        let bytes: Vec<u8> = values.flat_map(f32::to_le_bytes).collect();
        builder.tensor(name, dims, 0, &bytes)
    }
}

/// Constrói um CLIP pequeno com quatro patches e uma camada executada.
fn fixture(projector: &str, swapped: bool) -> Vec<u8> {
    let mut b = ModelBuilder::new()
        .meta_str("general.architecture", "clip")
        .meta_str("clip.projector_type", projector)
        .meta_u32("clip.vision.image_size", 4)
        .meta_u32("clip.vision.patch_size", 2)
        .meta_u32("clip.vision.embedding_length", 4)
        .meta_u32("clip.vision.attention.head_count", 2)
        .meta_u32("clip.vision.feed_forward_length", 8)
        .meta_u32("clip.vision.block_count", 2)
        .meta_f32("clip.vision.attention.layer_norm_epsilon", 1e-5);
    b = tensor(b, "v.patch_embd.weight", &[2, 2, 3, 4], -0.2);
    b = tensor(b, "v.class_embd", &[4], 0.0);
    b = tensor(b, "v.position_embd.weight", &[4, 5], 0.0);
    for name in ["ln1", "ln2"] {
        b = tensor(b, &format!("v.blk.0.{name}.weight"), &[4], 1.0);
        b = tensor(b, &format!("v.blk.0.{name}.bias"), &[4], 0.0);
    }
    for name in ["attn_q", "attn_k", "attn_v", "attn_out"] {
        b = tensor(b, &format!("v.blk.0.{name}.weight"), &[4, 4], -0.2);
    }
    let (up, down) = if swapped {
        ("v.blk.0.ffn_down.weight", "v.blk.0.ffn_up.weight")
    } else {
        ("v.blk.0.ffn_up.weight", "v.blk.0.ffn_down.weight")
    };
    b = tensor(b, up, &[4, 8], -0.2);
    b = tensor(b, down, &[8, 4], -0.2);
    b = tensor(b, "mm.0.weight", &[4, 6], -0.2);
    b = tensor(b, "mm.2.weight", &[6, 6], -0.2);
    b.build()
}

#[test]
fn encoder_produz_embeddings_dependentes_da_imagem() {
    let file = write_temp(&fixture("mlp", false));
    let vision = LlavaVision::open(file.path()).expect("mmproj");
    assert_eq!(vision.image_tokens(), 4);
    assert_eq!(vision.output_width(), 6);
    let backend = CpuBackend::default();
    let red: Vec<u8> = [255, 0, 0].repeat(16);
    let blue: Vec<u8> = [0, 0, 255].repeat(16);
    let a = vision.encode_rgb(&backend, 4, 4, &red).expect("vermelho");
    let b = vision.encode_rgb(&backend, 4, 4, &blue).expect("azul");
    assert_eq!(a.shape().dims(), &[4, 6]);
    assert!(a.as_f32().expect("F32").iter().all(|x| x.is_finite()));
    assert_ne!(a.as_f32(), b.as_f32());
    assert!(vision.encode_rgb(&backend, 4, 4, &[0; 3]).is_err());
    let png = tempfile::Builder::new()
        .suffix(".png")
        .tempfile()
        .expect("arquivo");
    let image = image::RgbImage::from_raw(4, 4, red).expect("RGB");
    image.save(png.path()).expect("PNG");
    let decoded = vision
        .encode_file(&backend, png.path())
        .expect("PNG codificado");
    assert_eq!(a.as_f32(), decoded.as_f32());
}

#[test]
fn rejeita_projetor_incompativel() {
    let file = write_temp(&fixture("ldp", false));
    assert!(LlavaVision::open(file.path()).is_err());
}

#[test]
fn aceita_nomes_ffn_legados_invertidos() {
    let normal = write_temp(&fixture("mlp", false));
    let legacy = write_temp(&fixture("mlp", true));
    let a = LlavaVision::open(normal.path()).expect("normal");
    let b = LlavaVision::open(legacy.path()).expect("legado");
    let cpu = CpuBackend::default();
    let rgb = [60, 90, 120].repeat(16);
    let x = a.encode_rgb(&cpu, 4, 4, &rgb).expect("normal");
    let y = b.encode_rgb(&cpu, 4, 4, &rgb).expect("legado");
    assert_eq!(x.as_f32(), y.as_f32());
}
