//! Host x86_64 CPUID feature probe (x86-64-v3 baseline + optional extensions + Ring 0 XSAVE enable).

use core::arch::asm;
use core::arch::x86_64::__cpuid_count;

#[derive(Debug, Clone, Copy)]
pub struct HostCpuFeatures {
    pub avx2: bool,
    pub bmi1: bool,
    pub bmi2: bool,
    pub fma: bool,
    pub pcid: bool,
    pub invpcid: bool,
    pub fsgsbase: bool,
    pub avx512f: bool,
}

/// Enable Ring 0 SSE + XSAVE/AVX state (`CR0.EM=0, CR0.TS=0, CR0.MP=1`, `CR4.OSFXSR|OSXMMEXCPT`,
/// and if supported `CR4.OSXSAVE=1` + `XCR0[2:0] = x87|SSE|AVX`).
/// Must be called on BSP and every AP before executing VEX/AVX/FMA/F16C/AVX-VNNI code.
pub fn enable_host_simd() {
    let leaf1 = __cpuid_count(1, 0);
    let has_xsave = (leaf1.ecx & (1 << 26)) != 0;
    let has_avx = (leaf1.ecx & (1 << 28)) != 0;

    unsafe {
        let mut cr0: u64;
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack, preserves_flags));
        cr0 = (cr0 & !((1u64 << 2) | (1u64 << 3))) | (1u64 << 1); // clear EM & TS, set MP
        asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack, preserves_flags));

        let mut cr4: u64;
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
        cr4 |= (1u64 << 9) | (1u64 << 10); // OSFXSR | OSXMMEXCPT
        if has_xsave {
            cr4 |= 1u64 << 18; // OSXSAVE
        }
        asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack, preserves_flags));

        if has_xsave {
            let mut lo: u32;
            let hi: u32;
            asm!(
                "xgetbv",
                in("ecx") 0u32,
                out("eax") lo,
                out("edx") hi,
                options(nomem, nostack, preserves_flags)
            );
            lo |= 0x3; // x87 + SSE
            if has_avx {
                lo |= 0x4; // AVX (YMM)
            }
            asm!(
                "xsetbv",
                in("ecx") 0u32,
                in("eax") lo,
                in("edx") hi,
                options(nomem, nostack, preserves_flags)
            );
        }
    }
}

impl HostCpuFeatures {
    pub fn detect() -> Self {
        let leaf1 = __cpuid_count(1, 0);
        let leaf7 = __cpuid_count(7, 0);

        let fma = (leaf1.ecx & (1 << 12)) != 0;
        let pcid = (leaf1.ecx & (1 << 17)) != 0;

        let fsgsbase = (leaf7.ebx & (1 << 0)) != 0;
        let bmi1 = (leaf7.ebx & (1 << 3)) != 0;
        let avx2 = (leaf7.ebx & (1 << 5)) != 0;
        let bmi2 = (leaf7.ebx & (1 << 8)) != 0;
        let invpcid = (leaf7.ebx & (1 << 10)) != 0;
        let avx512f = (leaf7.ebx & (1 << 16)) != 0;

        Self {
            avx2,
            bmi1,
            bmi2,
            fma,
            pcid,
            invpcid,
            fsgsbase,
            avx512f,
        }
    }

    pub fn meets_v3_baseline(&self) -> bool {
        self.avx2 && self.bmi1 && self.bmi2 && self.fma
    }
}
