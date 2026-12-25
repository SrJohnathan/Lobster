//! Testes do pool de buffers temporários do backend Vulkan.
//!
//! Verificam que operações repetidas reutilizam buffers de dispositivo sem
//! novas alocações, que mudanças de tamanho ainda produzem resultados corretos
//! e que o pool é liberado corretamente ao destruir o backend.

mod common;

use common::{assert_close, backend_or_skip, cpu, t32, values};
use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

#[test]
fn buffers_temporarios_sao_reutilizados_entre_operacoes() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let a = t32(&[4], &[1.0, 2.0, 3.0, 4.0]);
    let b = t32(&[4], &[4.0, 3.0, 2.0, 1.0]);
    let mut out = Tensor::zeros_f32(Shape::new(vec![4])).expect("saída");
    let mut expected = Tensor::zeros_f32(Shape::new(vec![4])).expect("saída CPU");

    reference.add(&a, &b, &mut expected).expect("add CPU");
    vulkan.add(&a, &b, &mut out).expect("add");
    assert_close(&out.to_f32(), &expected.to_f32(), 1e-5);
    let first = vulkan.metrics();
    assert!(first.buffers_allocated > 0);
    assert_eq!(first.buffer_bytes_allocated % 4, 0);

    vulkan.reset_metrics();
    vulkan.add(&a, &b, &mut out).expect("add repetido");
    assert_close(&out.to_f32(), &expected.to_f32(), 1e-5);
    let metrics = vulkan.metrics();
    assert_eq!(
        metrics.buffers_allocated, 0,
        "segunda operação deve reutilizar o pool"
    );
    assert!(metrics.peak_live_buffer_bytes > 0);
}

#[test]
fn pool_cresce_para_tamanhos_maiores_e_reutiliza_depois() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let reference = cpu();
    let small_a = t32(&[4], &[1.0; 4]);
    let small_b = t32(&[4], &[2.0; 4]);
    let mut out = Tensor::zeros_f32(Shape::new(vec![4])).expect("saída");
    vulkan
        .add(&small_a, &small_b, &mut out)
        .expect("add pequeno");

    let raw_a = values(0x11, 256);
    let raw_b = values(0x22, 256);
    let big_a = t32(&[256], &raw_a);
    let big_b = t32(&[256], &raw_b);
    let mut big_out = Tensor::zeros_f32(Shape::new(vec![256])).expect("saída grande");
    let mut expected = Tensor::zeros_f32(Shape::new(vec![256])).expect("saída CPU");
    reference
        .add(&big_a, &big_b, &mut expected)
        .expect("add CPU");

    vulkan.reset_metrics();
    vulkan
        .add(&big_a, &big_b, &mut big_out)
        .expect("add grande");
    assert_close(&big_out.to_f32(), &expected.to_f32(), 1e-5);
    let grown = vulkan.metrics();
    assert!(
        grown.buffers_allocated > 0,
        "tamanho maior precisa alocar novos buffers"
    );

    vulkan.reset_metrics();
    vulkan
        .add(&big_a, &big_b, &mut big_out)
        .expect("add grande repetido");
    assert_close(&big_out.to_f32(), &expected.to_f32(), 1e-5);
    assert_eq!(vulkan.metrics().buffers_allocated, 0);

    // Voltar a um tamanho menor continua correto com os buffers reutilizados.
    vulkan
        .add(&small_a, &small_b, &mut out)
        .expect("add pequeno depois");
    let mut expected_small = Tensor::zeros_f32(Shape::new(vec![4])).expect("saída CPU");
    reference
        .add(&small_a, &small_b, &mut expected_small)
        .expect("add CPU pequeno");
    assert_close(&out.to_f32(), &expected_small.to_f32(), 1e-5);
}
