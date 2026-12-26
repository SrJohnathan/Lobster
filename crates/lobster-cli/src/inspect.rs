//! Implementação do subcomando `lobster inspect`.

use std::io::{self, Write};
use std::path::Path;

use lobster_llm_gguf::{GgufError, GgufSet, TensorInfo};

/// Abre o GGUF (único ou primeiro shard) e imprime seu resumo na saída padrão.
///
/// Retorna [`GgufError`] para falhas de abertura, validação ou escrita.
pub fn print(path: &Path) -> Result<(), GgufError> {
    let set = GgufSet::open(path)?;
    let stdout = io::stdout();
    let mut out = stdout.lock();

    writeln!(out, "Arquivo: {}", path.display())?;
    writeln!(out, "GGUF: v{}", set.version())?;
    writeln!(out, "Alinhamento: {}", set.primary().alignment())?;
    writeln!(out, "Offset dos dados: {}", set.primary().data_offset())?;
    writeln!(out, "Metadados: {}", set.metadata().len())?;
    writeln!(out, "Tensores: {}", set.tensors().count())?;

    if set.is_split() {
        writeln!(out, "Shards: {}", set.shard_count())?;
        for (index, shard) in set.shards().iter().enumerate() {
            let path = set
                .shard_path(index)
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            writeln!(
                out,
                "  shard {index}: {path} | {} tensores | offset dos dados {}",
                shard.tensors().len(),
                shard.data_offset()
            )?;
        }
    }

    writeln!(out)?;
    writeln!(out, "Metadados:")?;
    if set.metadata().is_empty() {
        writeln!(out, "  (nenhum)")?;
    }
    for (key, value) in set.metadata().iter() {
        writeln!(out, "  {key} = {value}")?;
    }

    writeln!(out)?;
    writeln!(out, "Tensores:")?;
    if set.tensors().next().is_none() {
        writeln!(out, "  (nenhum)")?;
    }
    for (shard, tensor) in set.tensors() {
        if set.is_split() {
            writeln!(out, "  [shard {shard}] {}", format_tensor(tensor))?;
        } else {
            writeln!(out, "  {}", format_tensor(tensor))?;
        }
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
