//! Memória física disponível para dimensionar caches opcionais do backend.

/// Retorna a memória física disponível em bytes, quando detectável.
///
/// No Windows consulta `GlobalMemoryStatusEx`; no Linux lê `MemAvailable` de
/// `/proc/meminfo`. Em outras plataformas retorna `None`.
pub(crate) fn available_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        windows_available_bytes()
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_mem_available(&text)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Extrai `MemAvailable` (em kB) do conteúdo de `/proc/meminfo`.
#[cfg(any(target_os = "linux", test))]
fn parse_mem_available(text: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let value = line.strip_prefix("MemAvailable:")?.trim();
        let mut fields = value.split_whitespace();
        let amount: u64 = fields.next()?.parse().ok()?;
        match fields.next()? {
            "kB" => amount.checked_mul(1024),
            _ => None,
        }
    })
}

#[cfg(windows)]
fn windows_available_bytes() -> Option<u64> {
    // Layout de MEMORYSTATUSEX (winbase.h): dois u32 seguidos de sete u64.
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: u32::try_from(std::mem::size_of::<MemoryStatusEx>()).ok()?,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `status` é uma estrutura válida com `length` preenchido; a API
    // do Windows apenas escreve na estrutura apontada.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0 && status.avail_phys > 0).then_some(status.avail_phys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn detecta_memoria_disponivel_no_windows() {
        let available = available_bytes().expect("GlobalMemoryStatusEx deve responder");
        assert!(available > 0);
    }

    #[test]
    fn extrai_mem_available_do_meminfo() {
        let sample = "MemTotal:       16300000 kB\nMemFree:         1000000 kB\nMemAvailable:    8000000 kB\nBuffers:          100000 kB\n";
        assert_eq!(parse_mem_available(sample), Some(8_000_000 * 1024));
        assert_eq!(parse_mem_available("MemTotal: 100 kB\n"), None);
        assert_eq!(parse_mem_available("MemAvailable: abc kB\n"), None);
        assert_eq!(parse_mem_available("MemAvailable: 100 MB\n"), None);
    }
}
