//! Verifica que o plano residente mantenha o armazenamento K/V q4_0 compacto.

use lobster_core_backend::Backend;
use lobster_core_vulkan::VulkanBackend;

use super::super::qsa_cache::QsaCache;
use crate::KvCacheDtype;

#[test]
#[ignore = "requer adaptador Vulkan"]
fn kv_q4_0_persiste_bytes_e_atualiza_uma_linha() {
    let cache = QsaCache::new_with_dtypes(1, 128, 32, 4, 4, KvCacheDtype::Q4_0, KvCacheDtype::Q4_0)
        .expect("cache q4_0");
    let (keys, values) = cache.kv_tensors();
    let gpu = VulkanBackend::new().expect("Vulkan");
    let mut plan = gpu
        .begin_device_plan()
        .expect("plano")
        .expect("plano Vulkan");
    let (keys_id, _values_id) = plan
        .attach_kv_cache_q4_0(7, 0, keys, values, 4)
        .expect("anexar KV q4_0");
    let row = vec![0x5a; 128 / 32 * 18];
    plan.upload_region_bytes(keys_id, row.len() as u64, &row)
        .expect("atualizar segunda posição");
    plan.request_readback(keys_id).expect("readback");
    plan.commit().expect("executar plano");

    let mut actual = keys.clone();
    plan.read_output(keys_id, &mut actual).expect("ler cache");
    let bytes = actual.as_bytes().expect("storage quantizado");
    assert_eq!(&bytes[row.len()..2 * row.len()], row.as_slice());
}
