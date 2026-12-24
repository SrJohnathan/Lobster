//! Cursor de leitura binária little-endian com verificação de limites.

use crate::error::GgufError;

/// Cursor sobre os bytes de um arquivo GGUF.
///
/// Todas as leituras verificam se há bytes suficientes antes de avançar, de
/// modo que arquivos truncados produzam [`GgufError::UnexpectedEof`] em vez de
/// panic ou acesso fora dos limites.
pub(crate) struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    /// Cria um cursor no início dos bytes informados.
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Offset absoluto atual no arquivo.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Quantidade de bytes ainda não lidos.
    pub(crate) fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// Consome exatamente `len` bytes ou retorna erro de arquivo truncado.
    pub(crate) fn take(&mut self, len: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(len).ok_or(GgufError::Overflow {
            what: "posição no arquivo",
        })?;
        if end > self.data.len() {
            return Err(GgufError::UnexpectedEof {
                offset: self.pos as u64,
                needed: len as u64,
            });
        }
        let bytes = &self.data[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    /// Lê um array de tamanho fixo `N`.
    pub(crate) fn read_array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let bytes = self.take(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    /// Lê um `u8`.
    pub(crate) fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_array::<1>()?[0])
    }

    /// Lê um `i8`.
    pub(crate) fn read_i8(&mut self) -> Result<i8, GgufError> {
        Ok(i8::from_le_bytes(self.read_array::<1>()?))
    }

    /// Lê um `u16` little-endian.
    pub(crate) fn read_u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    /// Lê um `i16` little-endian.
    pub(crate) fn read_i16(&mut self) -> Result<i16, GgufError> {
        Ok(i16::from_le_bytes(self.read_array::<2>()?))
    }

    /// Lê um `u32` little-endian.
    pub(crate) fn read_u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    /// Lê um `i32` little-endian.
    pub(crate) fn read_i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    /// Lê um `u64` little-endian.
    pub(crate) fn read_u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    /// Lê um `i64` little-endian.
    pub(crate) fn read_i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    /// Lê um `f32` little-endian.
    pub(crate) fn read_f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    /// Lê um `f64` little-endian.
    pub(crate) fn read_f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }

    /// Lê um booleano GGUF (qualquer byte diferente de zero é verdadeiro).
    pub(crate) fn read_bool(&mut self) -> Result<bool, GgufError> {
        Ok(self.read_u8()? != 0)
    }

    /// Lê uma string GGUF: comprimento `u64` seguido de bytes UTF-8.
    ///
    /// O comprimento é validado contra os bytes restantes antes de qualquer
    /// alocação, evitando reservas descontroladas vindas de arquivos malformados.
    pub(crate) fn read_string(&mut self) -> Result<String, GgufError> {
        let len = self.read_u64()?;
        if len > self.remaining() as u64 {
            return Err(GgufError::UnexpectedEof {
                offset: self.pos as u64,
                needed: len,
            });
        }
        let len = usize::try_from(len).map_err(|_| GgufError::Overflow {
            what: "comprimento de string",
        })?;
        let offset = self.pos as u64;
        let bytes = self.take(len)?;
        let text = std::str::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8 { offset })?;
        Ok(text.to_owned())
    }
}
