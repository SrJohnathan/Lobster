//! Gera em tempo de build as palavras SPIR-V dos shaders WGSL do backend
//! Vulkan.
//!
//! A tradução usa apenas `naga` (Rust puro), sem `glslc`/`glslang` nem
//! compilador C/C++. O resultado é escrito em `OUT_DIR/spirv_shaders.rs` como
//! arrays `[u32]` alinhados, na mesma ordem de [`ShaderKind`](../src/shader.rs).

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

/// Shaders na ordem dos índices de `ShaderKind` (sem a extensão `.wgsl`).
const SHADERS: [&str; 51] = [
    "mat_mul_dense",
    "mat_mul_quant",
    "rms_norm",
    "rope",
    "swiglu",
    "add",
    "add_bias",
    "embedding_dense",
    "embedding_quant",
    "attention_scores",
    "attention_output",
    "mat_mul_q4_k",
    "mat_mul_q6_k",
    "mat_mul_dense_multi",
    "mat_mul_quant_multi",
    "mat_mul_q4_k_multi",
    "mat_mul_q6_k_multi",
    "attention_flash",
    "mat_group",
    "mat_group_multi",
    "rope_pair",
    "mat_group_multi32",
    "kv_scatter",
    "gelu_mul",
    "rope_table",
    "copy_rows",
    "attention_flash_wide",
    "mat_mul_dense_f16",
    "mat_mul_dense_f16_multi",
    "mat_mul_q8_0",
    "quantize_q8_0",
    "rms_norm_grouped",
    "hc_sigmoid_mix",
    "hc_combine",
    "silu_scaled",
    "delta_conv_silu",
    "l2_norm_heads",
    "delta_gates",
    "delta_recurrence",
    "gated_norm_heads",
    "rms_norm_heads",
    "rope_table_partial",
    "kv_write_q4_0",
    "sigmoid_mul",
    "indexer_score",
    "indexer_pool",
    "attention_selected_q4_0",
    "dot_f32_rows",
    "hc_sigmoid_mix_batch",
    "hc_combine_batch",
    "argmax_rows",
];

fn main() {
    if let Err(err) = generate() {
        panic!("falha ao gerar SPIR-V dos shaders Vulkan: {err}");
    }
}

/// Compila cada WGSL embutido para SPIR-V 1.0 e gera o módulo Rust estático.
fn generate() -> Result<(), String> {
    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR ausente")?);
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").ok_or("OUT_DIR ausente")?);
    let shader_dir = manifest_dir.join("shaders");

    let mut generated = String::new();
    generated.push_str("// Gerado por build.rs; não editar.\n");
    generated.push_str("pub(crate) static SPIRV: [&[u32]; ");
    let _ = writeln!(generated, "{}] = [", SHADERS.len());

    for name in SHADERS {
        let path = shader_dir.join(format!("{name}.wgsl"));
        println!("cargo:rerun-if-changed={}", path.display());
        let raw = fs::read_to_string(&path)
            .map_err(|err| format!("{}: leitura falhou: {err}", path.display()))?;
        let source = expand_includes(&raw, &shader_dir, name)?;
        let words = compile(name, &source)?;
        generated.push_str("    &[\n");
        for chunk in words.chunks(16) {
            generated.push_str("        ");
            for word in chunk {
                let _ = write!(generated, "0x{word:08x}, ");
            }
            generated.push('\n');
        }
        generated.push_str("    ],\n");
    }
    generated.push_str("];\n");

    let output = out_dir.join("spirv_shaders.rs");
    fs::write(&output, generated)
        .map_err(|err| format!("{}: escrita falhou: {err}", output.display()))?;
    Ok(())
}

/// Expande diretivas `// include: <nome>` substituindo a linha pelo conteúdo
/// de `shaders/<nome>.wgsl` (usado pelo módulo numérico comum dos shaders).
fn expand_includes(
    source: &str,
    shader_dir: &std::path::Path,
    name: &str,
) -> Result<String, String> {
    let mut expanded = String::with_capacity(source.len());
    for line in source.lines() {
        if let Some(rest) = line.trim().strip_prefix("// include:") {
            let include = rest.trim();
            let path = shader_dir.join(format!("{include}.wgsl"));
            println!("cargo:rerun-if-changed={}", path.display());
            let body = fs::read_to_string(&path)
                .map_err(|err| format!("{name}: include {include} falhou: {err}"))?;
            expanded.push_str(&body);
            expanded.push('\n');
        } else {
            expanded.push_str(line);
            expanded.push('\n');
        }
    }
    Ok(expanded)
}

/// Traduz um shader WGSL para palavras SPIR-V 1.0 com entrada `main`.
fn compile(name: &str, source: &str) -> Result<Vec<u32>, String> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|err| format!("{name}: WGSL inválido: {err:?}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|err| format!("{name}: validação WGSL falhou: {err:?}"))?;
    let options = naga::back::spv::Options {
        lang_version: (1, 0),
        flags: naga::back::spv::WriterFlags::empty(),
        fake_missing_bindings: true,
        ..naga::back::spv::Options::default()
    };
    let pipeline_options = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "main".to_owned(),
    };
    naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline_options))
        .map_err(|err| format!("{name}: geração de SPIR-V falhou: {err:?}"))
}
