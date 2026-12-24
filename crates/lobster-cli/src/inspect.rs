//! Implementação do subcomando `lobster inspect`.

use std::io::{self, Write};
use std::path::Path;

use lobster_llm_gguf::{GgufError, GgufFile, TensorInfo};

/// Abre o arquivo GGUF e imprime seu resumo na saída padrão.
///
/// Retorna [`GgufError`] para falhas de abertura, validação ou escrita.
pub fn print(path: &Path) -> Result<(), GgufError> {
    let file = GgufFile::open(path)?;
    let stdout = io::stdout();
    let mut out = stdout.lock();

    writeln!(out, "Arquivo: {}", path.display())?;
    writeln!(out, "GGUF: v{}", file.version())?;
    writeln!(out, "Alinhamento: {}", file.alignment())?;
    writeln!(out, "Offset dos dados: {}", file.data_offset())?;
    writeln!(out, "Metadados: {}", file.metadata().len())?;
    writeln!(out, "Tensores: {}", file.tensors().len())?;

    writeln!(out)?;
    writeln!(out, "Metadados:")?;
    if file.metadata().is_empty() {
        writeln!(out, "  (nenhum)")?;
    }
    for (key, value) in file.metadata().iter() {
        writeln!(out, "  {key} = {value}")?;
    }

    writeln!(out)?;
    writeln!(out, "Tensores:")?;
    if file.tensors().is_empty() {
        writeln!(out, "  (nenhum)")?;
    }
    for tensor in file.tensors() {
        writeln!(out, "  {}", format_tensor(tensor))?;
    }

    Ok(())
}

/// Formata a linha de um tensor: nome, tipo, dimensões, elementos, offset e bytes.
fn format_tensor(tensor: &TensorInfo) -> String {
    let dims = if tensor.dims().is_empty() {
        "[]".to_owned()
    } else {
        let values: Vec<String> = tensor.dims().iter().map(u64::to_string).collect();
        format!("[{}]", values.join(", "))
    };
    format!(
        "{} | {} | {} | {} elementos | offset {} | {} bytes",
        tensor.name(),
        tensor.ggml_type().as_str(),
        dims,
        tensor.element_count(),
        tensor.offset(),
        tensor.byte_size()
    )
}
