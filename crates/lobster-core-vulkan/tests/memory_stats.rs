//! Testes do contador de memória de dispositivo do backend Vulkan.

mod common;

use common::{backend_or_skip, t16, t32, values};
use lobster_core_backend::Backend;
use lobster_core_tensor::{Shape, Tensor};

// O contador precisa refletir alocações reais e buffers lógicos do encode e
// voltar o pico ao uso atual após reset.
#[test]
fn contador_de_memoria_conta_alocacoes_e_reset() {
    let Some(vulkan) = backend_or_skip() else {
        return;
    };
    vulkan.reset_device_memory_peak();
    let base = Backend::device_memory_stats(&vulkan).expect("stats Vulkan");
    assert_eq!(base.peak_allocated_bytes, base.allocated_bytes);
    assert_eq!(base.peak_live_buffer_bytes, base.live_buffer_bytes);

    let weight = t16(&[5, 17], &values(0x71, 5 * 17));
    let input = t32(&[3, 17], &values(0x72, 3 * 17));
    let mut output = Tensor::zeros_f32(Shape::new(vec![3, 5])).expect("saída");
    vulkan
        .mat_mul_transient(&weight, &input, &mut output)
        .expect("vulkan");

    let after = Backend::device_memory_stats(&vulkan).expect("stats");
    assert!(
        after.live_buffer_bytes > base.live_buffer_bytes,
        "buffers lógicos do encoder deveriam aparecer no contador"
    );
    assert!(after.peak_live_buffer_bytes >= after.live_buffer_bytes);
    assert!(after.allocated_bytes > base.allocated_bytes);
    assert!(after.peak_allocated_bytes >= after.allocated_bytes);

    vulkan.reset_device_memory_peak();
    let reset = Backend::device_memory_stats(&vulkan).expect("stats");
    assert_eq!(reset.peak_allocated_bytes, reset.allocated_bytes);
    assert_eq!(reset.peak_live_buffer_bytes, reset.live_buffer_bytes);
}
