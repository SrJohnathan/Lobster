//! Fixture GGUF mínima para os testes de integração do CLI.

#![allow(dead_code)]

use std::io::Write;

use tempfile::NamedTempFile;

/// Escreve uma string GGUF (comprimento `u64` + bytes UTF-8).
fn push_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

/// Escreve um `u32` little-endian.
fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Monta um GGUF v3 com três metadados e um tensor F32 de 4 elementos.
pub fn minimal_gguf() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    push_u32(&mut out, 3);
    out.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
    out.extend_from_slice(&3u64.to_le_bytes()); // n_kv

    push_string(&mut out, "general.architecture");
    push_u32(&mut out, 8); // string
    push_string(&mut out, "llama");

    push_string(&mut out, "general.alignment");
    push_u32(&mut out, 4); // uint32
    push_u32(&mut out, 32);

    push_string(&mut out, "tokenizer.ggml.tokens");
    push_u32(&mut out, 9); // array
    push_u32(&mut out, 8); // elementos string
    out.extend_from_slice(&2u64.to_le_bytes());
    push_string(&mut out, "a");
    push_string(&mut out, "b");

    push_string(&mut out, "w");
    push_u32(&mut out, 1); // n_dims
    out.extend_from_slice(&4u64.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes()); // f32
    out.extend_from_slice(&0u64.to_le_bytes()); // offset

    let padded = out.len().div_ceil(32) * 32;
    out.resize(padded, 0);
    out.extend_from_slice(&[0u8; 16]);
    out
}

/// Grava os bytes em um arquivo temporário que permanece vivo enquanto retornado.
pub fn write_temp(bytes: &[u8]) -> NamedTempFile {
    let mut file = NamedTempFile::new().expect("criar arquivo temporário");
    file.write_all(bytes).expect("escrever fixture");
    file.flush().expect("flush da fixture");
    file
}
