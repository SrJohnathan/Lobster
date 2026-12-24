//! Testes dos tipos ggml e seus tamanhos de bloco.

use lobster_llm_gguf::GgmlType;

#[test]
fn tamanhos_de_bloco_dos_formatos_iniciais() {
    let cases = [
        (GgmlType::F32, 1, 4),
        (GgmlType::F16, 1, 2),
        (GgmlType::Q8_0, 32, 34),
        (GgmlType::Q4_0, 32, 18),
        (GgmlType::Q4_K, 256, 144),
        (GgmlType::Q6_K, 256, 210),
    ];
    for (ty, block_size, type_size) in cases {
        assert_eq!(ty.block_size(), block_size, "bloco de {}", ty.as_str());
        assert_eq!(ty.type_size(), type_size, "bytes de {}", ty.as_str());
    }
}

#[test]
fn ids_removidos_e_desconhecidos_sao_rejeitados() {
    for id in [4, 5, 31, 32, 33, 36, 37, 38, 99, -1] {
        assert!(
            GgmlType::from_i32(id).is_none(),
            "id {id} deve ser rejeitado"
        );
    }
}

#[test]
fn nomes_dos_formatos_iniciais() {
    assert_eq!(GgmlType::Q8_0.as_str(), "q8_0");
    assert_eq!(GgmlType::Q4_K.as_str(), "q4_K");
    assert_eq!(GgmlType::Q6_K.as_str(), "q6_K");
    assert_eq!(GgmlType::BF16.as_str(), "bf16");
}
