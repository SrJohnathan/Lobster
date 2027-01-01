use super::*;

fn stops(items: &[&str]) -> StopSequences {
    StopSequences::new(items.iter().map(|item| (*item).to_owned())).expect("stops")
}

#[test]
fn corta_no_inicio_da_sequencia_de_parada() {
    let mut stop = stops(&["\nUser:"]);
    let (first, stopped) = stop.process("Olá");
    assert_eq!(first, "Olá");
    assert!(!stopped);
    let (second, stopped) = stop.process("Olá\nUs");
    assert_eq!(second, "");
    assert!(!stopped);
    let (third, stopped) = stop.process("Olá\nUser: mais");
    assert_eq!(third, "");
    assert!(stopped);
    assert_eq!(stop.flush("Olá\nUser: mais"), "");
}

#[test]
fn multiplas_paradas_escolhe_a_mais_cedo_e_flush_emite_retido() {
    let mut stop = stops(&["END", "STOP"]);
    let (delta, stopped) = stop.process("abcST");
    assert_eq!(delta, "abc");
    assert!(!stopped);
    let (delta, stopped) = stop.process("abcSTOPxyz");
    assert_eq!(delta, "");
    assert!(stopped);

    let mut trailing = stops(&["END"]);
    let (delta, stopped) = trailing.process("abcE");
    assert_eq!(delta, "abc");
    assert!(!stopped);
    assert_eq!(trailing.flush("abcE"), "E");
}

#[test]
fn texto_parcial_menor_nao_repete_o_ja_emitido() {
    let mut stop = stops(&[]);
    let (first, _) = stop.process("abc");
    assert_eq!(first, "abc");
    let (partial, _) = stop.process("");
    assert_eq!(partial, "");
    let (rest, _) = stop.process("abcdef");
    assert_eq!(rest, "def");
}

#[test]
fn valida_limite_de_quatro_paradas_e_ignora_vazias() {
    let many = StopSequences::new(["a", "b", "c", "d", "e"].iter().map(|s| (*s).to_owned()));
    assert!(matches!(many, Err(RuntimeError::InvalidSampling(_))));
    let empty = StopSequences::new([String::new()]).expect("vazio");
    assert!(empty.is_empty());
}
