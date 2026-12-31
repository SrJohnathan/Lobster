//! Valida atualizações parciais de buffers do plano residente.

mod common;

use common::backend_or_skip;
use lobster_core_backend::Backend;
use lobster_core_tensor::{DType, Shape, Tensor};

#[test]
fn upload_region_atualiza_intervalo_e_valida_limites() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    let mut plan = vulkan
        .begin_device_plan()
        .expect("criar plano")
        .expect("plano Vulkan");
    let tensor = plan
        .alloc(Shape::new(vec![8]), DType::F32)
        .expect("alocar tensor");
    let zeros = Tensor::zeros_f32(Shape::new(vec![8])).expect("zeros");
    plan.upload(tensor, &zeros).expect("inicializar tensor");

    let values = [10.0f32, 20.0];
    let bytes = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    plan.upload_region_bytes(tensor, 2 * 4, &bytes)
        .expect("atualizar região");
    assert!(plan.upload_region_bytes(tensor, 2, &bytes).is_err());
    assert!(plan.upload_region_bytes(tensor, 7 * 4, &bytes).is_err());

    plan.request_readback(tensor).expect("solicitar readback");
    plan.commit().expect("executar plano");
    let mut output = Tensor::zeros_f32(Shape::new(vec![8])).expect("saída");
    plan.read_output(tensor, &mut output).expect("ler saída");
    assert_eq!(
        output.as_f32().expect("F32"),
        &[0.0, 0.0, 10.0, 20.0, 0.0, 0.0, 0.0, 0.0]
    );
}
