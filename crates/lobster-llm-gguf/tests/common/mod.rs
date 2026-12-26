//! Construtor de arquivos GGUF sintéticos usados nos testes.

#![allow(dead_code)]

use std::io::Write;

use tempfile::NamedTempFile;

/// Escreve uma string GGUF (comprimento `u64` + bytes UTF-8).
pub fn push_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

/// Escreve um `u32` little-endian.
pub fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Escreve um `i32` little-endian.
pub fn push_i32(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Arredonda `value` para o próximo múltiplo de `alignment`.
fn align_up(value: usize, alignment: usize) -> usize {
    let remainder = value % alignment;
    if remainder == 0 {
        value
    } else {
        value + (alignment - remainder)
    }
}

/// Monta arquivos GGUF completos em memória para os testes.
pub struct ModelBuilder {
    version: u32,
    alignment: u64,
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<u8>,
    n_tensors: u64,
    data: Vec<u8>,
}

impl ModelBuilder {
    /// Cria um builder com versão 3 e alinhamento padrão de 32 bytes.
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: 32,
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
            n_tensors: 0,
            data: Vec::new(),
        }
    }

    /// Define a versão do cabeçalho GGUF.
    pub fn version(mut self, version: u32) -> Self {
        self.version = version;
        self
    }

    /// Define o alinhamento da seção de dados e grava `general.alignment`.
    pub fn alignment(mut self, alignment: u32) -> Self {
        self.alignment = u64::from(alignment);
        self.meta_u32("general.alignment", alignment)
    }

    /// Adiciona um metadado `uint32`.
    pub fn meta_u32(mut self, key: &str, value: u32) -> Self {
        self.push_key(key, 4);
        push_u32(&mut self.kv, value);
        self
    }

    /// Adiciona um metadado `uint16`.
    pub fn meta_u16(mut self, key: &str, value: u16) -> Self {
        self.push_key(key, 2);
        self.kv.extend_from_slice(&value.to_le_bytes());
        self
    }

    /// Adiciona um metadado `int32`.
    pub fn meta_i32(mut self, key: &str, value: i32) -> Self {
        self.push_key(key, 5);
        push_i32(&mut self.kv, value);
        self
    }

    /// Adiciona um metadado `string`.
    pub fn meta_str(mut self, key: &str, value: &str) -> Self {
        self.push_key(key, 8);
        push_string(&mut self.kv, value);
        self
    }

    /// Adiciona um metadado array de strings.
    pub fn meta_string_array(mut self, key: &str, values: &[&str]) -> Self {
        self.push_key(key, 9);
        push_u32(&mut self.kv, 8);
        self.kv
            .extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            push_string(&mut self.kv, value);
        }
        self
    }

    /// Adiciona um tensor com offset alinhado automático e dados no payload.
    pub fn tensor(mut self, name: &str, dims: &[u64], ggml_type: i32, payload: &[u8]) -> Self {
        let alignment = self.alignment as usize;
        let padded = align_up(self.data.len(), alignment);
        self.data.resize(padded, 0);
        let offset = self.data.len() as u64;
        self.data.extend_from_slice(payload);
        self.push_tensor_info(name, dims, ggml_type, offset);
        self
    }

    /// Adiciona apenas a informação do tensor, com offset escolhido pelo teste.
    pub fn tensor_at(mut self, name: &str, dims: &[u64], ggml_type: i32, offset: u64) -> Self {
        self.push_tensor_info(name, dims, ggml_type, offset);
        self
    }

    /// Define manualmente os bytes da seção de dados.
    pub fn data_bytes(mut self, bytes: &[u8]) -> Self {
        self.data = bytes.to_vec();
        self
    }

    /// Serializa o arquivo GGUF completo.
    pub fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        push_u32(&mut out, self.version);
        out.extend_from_slice(&self.n_tensors.to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kv);
        out.extend_from_slice(&self.tensors);
        if self.n_tensors > 0 {
            let padded = align_up(out.len(), self.alignment as usize);
            out.resize(padded, 0);
        }
        out.extend_from_slice(&self.data);
        out
    }

    /// Registra a chave e o tipo de um metadado.
    fn push_key(&mut self, key: &str, type_id: u32) {
        push_string(&mut self.kv, key);
        push_u32(&mut self.kv, type_id);
        self.n_kv += 1;
    }

    /// Serializa a informação de um tensor no bloco de índice.
    fn push_tensor_info(&mut self, name: &str, dims: &[u64], ggml_type: i32, offset: u64) {
        push_string(&mut self.tensors, name);
        push_u32(&mut self.tensors, dims.len() as u32);
        for &dim in dims {
            self.tensors.extend_from_slice(&dim.to_le_bytes());
        }
        push_i32(&mut self.tensors, ggml_type);
        self.tensors.extend_from_slice(&offset.to_le_bytes());
        self.n_tensors += 1;
    }
}

/// Grava os bytes em um arquivo temporário que permanece vivo enquanto retornado.
pub fn write_temp(bytes: &[u8]) -> NamedTempFile {
    let mut file = NamedTempFile::new().expect("criar arquivo temporário");
    file.write_all(bytes).expect("escrever fixture");
    file.flush().expect("flush da fixture");
    file
}
