//! Construtor mínimo de arquivos GGUF com vocabulário para testes do tokenizer.

#![allow(dead_code)]

use std::fs;
use std::io::Write;
use std::path::Path;

use tempfile::NamedTempFile;

/// Separador usado pelo llama.cpp entre os textos de entrada.
const SEPARATOR: &str = "\n__ggml_vocab_test__\n";

/// Lê os pares (texto, tokens esperados) de uma fixture `.inp`/`.out`.
///
/// `stem` é o nome base dos arquivos, por exemplo `ggml-vocab-gpt-2.gguf`.
pub fn load_vocab_cases(dir: &Path, stem: &str) -> Vec<(String, Vec<u32>)> {
    let raw_inputs = fs::read_to_string(dir.join(format!("{stem}.inp"))).expect("ler .inp");
    let raw_outputs = fs::read_to_string(dir.join(format!("{stem}.out"))).expect("ler .out");

    let mut inputs = Vec::new();
    let mut position = 0;
    while position < raw_inputs.len() {
        match raw_inputs[position..].find(SEPARATOR) {
            Some(relative) => {
                inputs.push(raw_inputs[position..position + relative].to_owned());
                position += relative + SEPARATOR.len();
            }
            None => {
                inputs.push(raw_inputs[position..].to_owned());
                break;
            }
        }
    }

    let outputs: Vec<Vec<u32>> = raw_outputs
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|value| value.parse::<u32>().expect("id de token válido"))
                .collect()
        })
        .collect();

    assert_eq!(
        inputs.len(),
        outputs.len(),
        "quantidade de entradas e saídas de referência difere"
    );
    inputs.into_iter().zip(outputs).collect()
}

/// Escreve uma string GGUF (comprimento `u64` + bytes UTF-8).
pub fn push_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

/// Escreve um `u32` little-endian.
pub fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Monta um GGUF v3 sem tensores, apenas com metadados.
pub struct VocabBuilder {
    kv: Vec<u8>,
    n_kv: u64,
}

impl VocabBuilder {
    /// Cria um builder vazio.
    pub fn new() -> Self {
        Self {
            kv: Vec::new(),
            n_kv: 0,
        }
    }

    /// Adiciona um metadado `string`.
    pub fn meta_str(mut self, key: &str, value: &str) -> Self {
        self.push_key(key, 8);
        push_string(&mut self.kv, value);
        self
    }

    /// Adiciona um metadado `bool`.
    pub fn meta_bool(mut self, key: &str, value: bool) -> Self {
        self.push_key(key, 7);
        self.kv.push(u8::from(value));
        self
    }

    /// Adiciona um metadado `uint32`.
    pub fn meta_u32(mut self, key: &str, value: u32) -> Self {
        self.push_key(key, 4);
        push_u32(&mut self.kv, value);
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

    /// Adiciona um metadado array de `int32`.
    pub fn meta_i32_array(mut self, key: &str, values: &[i32]) -> Self {
        self.push_key(key, 9);
        push_u32(&mut self.kv, 5);
        self.kv
            .extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            self.kv.extend_from_slice(&value.to_le_bytes());
        }
        self
    }

    /// Adiciona um metadado array de `float32`.
    pub fn meta_f32_array(mut self, key: &str, values: &[f32]) -> Self {
        self.push_key(key, 9);
        push_u32(&mut self.kv, 6);
        self.kv
            .extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            self.kv.extend_from_slice(&value.to_le_bytes());
        }
        self
    }

    /// Serializa o arquivo GGUF v3 sem tensores.
    pub fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        push_u32(&mut out, 3);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kv);
        out
    }

    /// Registra a chave e o tipo de um metadado.
    fn push_key(&mut self, key: &str, type_id: u32) {
        push_string(&mut self.kv, key);
        push_u32(&mut self.kv, type_id);
        self.n_kv += 1;
    }
}

/// Grava os bytes em um arquivo temporário que permanece vivo enquanto retornado.
pub fn write_temp(bytes: &[u8]) -> NamedTempFile {
    let mut file = NamedTempFile::new().expect("criar arquivo temporário");
    file.write_all(bytes).expect("escrever fixture");
    file.flush().expect("flush da fixture");
    file
}
