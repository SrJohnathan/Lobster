//! Construtor de arquivos GGUF sintéticos para os testes de modelos.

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

/// Monta arquivos GGUF completos em memória.
pub struct ModelBuilder {
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<u8>,
    n_tensors: u64,
    data: Vec<u8>,
}

impl ModelBuilder {
    /// Cria um builder GGUF v3 com alinhamento padrão de 32 bytes.
    pub fn new() -> Self {
        Self {
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
            n_tensors: 0,
            data: Vec::new(),
        }
    }

    /// Adiciona um metadado `uint32`.
    pub fn meta_u32(mut self, key: &str, value: u32) -> Self {
        self.push_key(key, 4);
        push_u32(&mut self.kv, value);
        self
    }

    /// Adiciona um metadado `int32`.
    pub fn meta_i32(mut self, key: &str, value: i32) -> Self {
        self.push_key(key, 5);
        push_i32(&mut self.kv, value);
        self
    }

    /// Adiciona um metadado `float32`.
    pub fn meta_f32(mut self, key: &str, value: f32) -> Self {
        self.push_key(key, 6);
        self.kv.extend_from_slice(&value.to_le_bytes());
        self
    }

    /// Adiciona um metadado `string`.
    pub fn meta_str(mut self, key: &str, value: &str) -> Self {
        self.push_key(key, 8);
        push_string(&mut self.kv, value);
        self
    }

    /// Adiciona um array de booleanos.
    pub fn meta_bools(mut self, key: &str, values: &[bool]) -> Self {
        self.push_key(key, 9);
        push_u32(&mut self.kv, 7);
        self.kv
            .extend_from_slice(&(values.len() as u64).to_le_bytes());
        self.kv.extend(values.iter().map(|&v| u8::from(v)));
        self
    }

    /// Adiciona um array de inteiros `int32`.
    pub fn meta_i32_array(mut self, key: &str, values: &[i32]) -> Self {
        self.push_key(key, 9);
        push_u32(&mut self.kv, 5);
        self.kv
            .extend_from_slice(&(values.len() as u64).to_le_bytes());
        for &value in values {
            push_i32(&mut self.kv, value);
        }
        self
    }

    /// Adiciona um array de inteiros `uint64`.
    pub fn meta_u64_array(mut self, key: &str, values: &[u64]) -> Self {
        self.push_key(key, 9);
        push_u32(&mut self.kv, 10);
        self.kv
            .extend_from_slice(&(values.len() as u64).to_le_bytes());
        for &value in values {
            self.kv.extend_from_slice(&value.to_le_bytes());
        }
        self
    }

    /// Adiciona um tensor com offset alinhado automático e payload cru.
    pub fn tensor(mut self, name: &str, dims: &[u64], ggml_type: i32, payload: &[u8]) -> Self {
        let alignment = 32usize;
        let padded = align_up(self.data.len(), alignment);
        self.data.resize(padded, 0);
        let offset = self.data.len() as u64;
        self.data.extend_from_slice(payload);
        self.push_tensor_info(name, dims, ggml_type, offset);
        self
    }

    /// Serializa o arquivo GGUF completo.
    pub fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        push_u32(&mut out, 3);
        out.extend_from_slice(&self.n_tensors.to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kv);
        out.extend_from_slice(&self.tensors);
        if self.n_tensors > 0 {
            let padded = align_up(out.len(), 32);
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
