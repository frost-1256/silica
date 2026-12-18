//! Runtime x86_64 host ISA detection (`x86-64-v3` baseline + optional extensions).
//!
//! Detects both required `x86-64-v3` features (`AVX`, `AVX2`, `BMI1`, `BMI2`, `FMA`, `F16C`,
//! `LZCNT`, `MOVBE`, `POPCNT`, `SSE4.1`, `SSE4.2`) and optional host extensions (`AES-NI`,
//! `PCLMULQDQ`, `SHA-NI`, `AVX-VNNI`, `GFNI`, `ADX`, `CLFLUSHOPT`, `CLWB`, `VAES`, `VPCLMULQDQ`).
//!
//! All VEX/AVX/FMA/F16C/AVX-VNNI flags are strictly gated on both `CPUID.1:ECX.OSXSAVE` and
//! `XGETBV(0) & 0x6 == 0x6` so Ring 0 / bare-metal code can never trigger `#UD` if `XCR0`
//! has not enabled AVX state yet.

use core::arch::asm;
use core::arch::x86_64::__cpuid_count;
use core::sync::atomic::{AtomicU64, Ordering};

const BIT_SSE4_1: u64 = 1 << 0;
const BIT_SSE4_2: u64 = 1 << 1;
const BIT_POPCNT: u64 = 1 << 2;
const BIT_MOVBE: u64 = 1 << 3;
const BIT_LZCNT: u64 = 1 << 4;
const BIT_BMI1: u64 = 1 << 5;
const BIT_BMI2: u64 = 1 << 6;
const BIT_AVX: u64 = 1 << 7;
const BIT_AVX2: u64 = 1 << 8;
const BIT_FMA: u64 = 1 << 9;
const BIT_F16C: u64 = 1 << 10;
const BIT_AESNI: u64 = 1 << 11;
const BIT_PCLMULQDQ: u64 = 1 << 12;
const BIT_SHA_NI: u64 = 1 << 13;
const BIT_AVX_VNNI: u64 = 1 << 14;
const BIT_GFNI: u64 = 1 << 15;
const BIT_ADX: u64 = 1 << 16;
const BIT_CLFLUSHOPT: u64 = 1 << 17;
const BIT_CLWB: u64 = 1 << 18;
const BIT_VAES: u64 = 1 << 19;
const BIT_VPCLMULQDQ: u64 = 1 << 20;
const BIT_SSSE3: u64 = 1 << 21;

const BIT_INITIALIZED: u64 = 1 << 63;

static HOST_ISA_BITS: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostIsa {
    pub ssse3: bool,
    pub sse4_1: bool,
    pub sse4_2: bool,
    pub popcnt: bool,
    pub movbe: bool,
    pub lzcnt: bool,
    pub bmi1: bool,
    pub bmi2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub aesni: bool,
    pub pclmulqdq: bool,
    pub sha_ni: bool,
    pub avx_vnni: bool,
    pub gfni: bool,
    pub adx: bool,
    pub clflushopt: bool,
    pub clwb: bool,
    pub vaes: bool,
    pub vpclmulqdq: bool,
}

impl HostIsa {
    /// Conservative x86_64 baseline (SSE2 only, no v3 or optional extensions).
    pub const fn baseline() -> Self {
        Self {
            ssse3: false,
            sse4_1: false,
            sse4_2: false,
            popcnt: false,
            movbe: false,
            lzcnt: false,
            bmi1: false,
            bmi2: false,
            avx: false,
            avx2: false,
            fma: false,
            f16c: false,
            aesni: false,
            pclmulqdq: false,
            sha_ni: false,
            avx_vnni: false,
            gfni: false,
            adx: false,
            clflushopt: false,
            clwb: false,
            vaes: false,
            vpclmulqdq: false,
        }
    }

    #[inline]
    pub const fn has_v3(&self) -> bool {
        self.ssse3
            && self.sse4_1
            && self.sse4_2
            && self.popcnt
            && self.movbe
            && self.lzcnt
            && self.bmi1
            && self.bmi2
            && self.avx
            && self.avx2
            && self.fma
            && self.f16c
    }

    pub const fn to_bits(self) -> u64 {
        let mut b = BIT_INITIALIZED;
        if self.ssse3 { b |= BIT_SSSE3; }
        if self.sse4_1 { b |= BIT_SSE4_1; }
        if self.sse4_2 { b |= BIT_SSE4_2; }
        if self.popcnt { b |= BIT_POPCNT; }
        if self.movbe { b |= BIT_MOVBE; }
        if self.lzcnt { b |= BIT_LZCNT; }
        if self.bmi1 { b |= BIT_BMI1; }
        if self.bmi2 { b |= BIT_BMI2; }
        if self.avx { b |= BIT_AVX; }
        if self.avx2 { b |= BIT_AVX2; }
        if self.fma { b |= BIT_FMA; }
        if self.f16c { b |= BIT_F16C; }
        if self.aesni { b |= BIT_AESNI; }
        if self.pclmulqdq { b |= BIT_PCLMULQDQ; }
        if self.sha_ni { b |= BIT_SHA_NI; }
        if self.avx_vnni { b |= BIT_AVX_VNNI; }
        if self.gfni { b |= BIT_GFNI; }
        if self.adx { b |= BIT_ADX; }
        if self.clflushopt { b |= BIT_CLFLUSHOPT; }
        if self.clwb { b |= BIT_CLWB; }
        if self.vaes { b |= BIT_VAES; }
        if self.vpclmulqdq { b |= BIT_VPCLMULQDQ; }
        b
    }

    #[inline]
    pub const fn from_bits(b: u64) -> Self {
        Self {
            ssse3: (b & BIT_SSSE3) != 0,
            sse4_1: (b & BIT_SSE4_1) != 0,
            sse4_2: (b & BIT_SSE4_2) != 0,
            popcnt: (b & BIT_POPCNT) != 0,
            movbe: (b & BIT_MOVBE) != 0,
            lzcnt: (b & BIT_LZCNT) != 0,
            bmi1: (b & BIT_BMI1) != 0,
            bmi2: (b & BIT_BMI2) != 0,
            avx: (b & BIT_AVX) != 0,
            avx2: (b & BIT_AVX2) != 0,
            fma: (b & BIT_FMA) != 0,
            f16c: (b & BIT_F16C) != 0,
            aesni: (b & BIT_AESNI) != 0,
            pclmulqdq: (b & BIT_PCLMULQDQ) != 0,
            sha_ni: (b & BIT_SHA_NI) != 0,
            avx_vnni: (b & BIT_AVX_VNNI) != 0,
            gfni: (b & BIT_GFNI) != 0,
            adx: (b & BIT_ADX) != 0,
            clflushopt: (b & BIT_CLFLUSHOPT) != 0,
            clwb: (b & BIT_CLWB) != 0,
            vaes: (b & BIT_VAES) != 0,
            vpclmulqdq: (b & BIT_VPCLMULQDQ) != 0,
        }
    }

    /// Probe live CPUID leaves and `XGETBV(0)` directly on the current CPU.
    pub fn detect_hardware() -> Self {
        let leaf0 = __cpuid_count(0, 0);
        let max_leaf = leaf0.eax;
        let leaf1 = if max_leaf >= 1 {
            __cpuid_count(1, 0)
        } else {
            return Self::baseline();
        };

        let pclmulqdq = (leaf1.ecx & (1 << 1)) != 0;
        let ssse3 = (leaf1.ecx & (1 << 9)) != 0;
        let fma_hw = (leaf1.ecx & (1 << 12)) != 0;
        let sse4_1 = (leaf1.ecx & (1 << 19)) != 0;
        let sse4_2 = (leaf1.ecx & (1 << 20)) != 0;
        let movbe = (leaf1.ecx & (1 << 22)) != 0;
        let popcnt = (leaf1.ecx & (1 << 23)) != 0;
        let aesni = (leaf1.ecx & (1 << 25)) != 0;
        let osxsave = (leaf1.ecx & (1 << 27)) != 0;
        let avx_hw = (leaf1.ecx & (1 << 28)) != 0;
        let f16c_hw = (leaf1.ecx & (1 << 29)) != 0;

        // Verify XCR0[2:1] (SSE + AVX state) is actively enabled by OS/Ring-0 monitor.
        let avx_os_ready = if osxsave && avx_hw {
            let lo: u32;
            let hi: u32;
            unsafe {
                asm!(
                    "xgetbv",
                    in("ecx") 0u32,
                    out("eax") lo,
                    out("edx") hi,
                    options(nomem, nostack, preserves_flags)
                );
            }
            let _ = hi;
            (lo & 0x6) == 0x6
        } else {
            false
        };

        let (bmi1, avx2_hw, bmi2, adx, clflushopt, clwb, sha_ni, gfni, vaes_hw, vpclmul_hw, avx_vnni_hw) =
            if max_leaf >= 7 {
                let leaf7_0 = __cpuid_count(7, 0);
                let max_sub = leaf7_0.eax;
                let avx_vnni_hw = if max_sub >= 1 {
                    let leaf7_1 = __cpuid_count(7, 1);
                    (leaf7_1.eax & (1 << 4)) != 0
                } else {
                    false
                };
                (
                    (leaf7_0.ebx & (1 << 3)) != 0,
                    (leaf7_0.ebx & (1 << 5)) != 0,
                    (leaf7_0.ebx & (1 << 8)) != 0,
                    (leaf7_0.ebx & (1 << 19)) != 0,
                    (leaf7_0.ebx & (1 << 23)) != 0,
                    (leaf7_0.ebx & (1 << 24)) != 0,
                    (leaf7_0.ebx & (1 << 29)) != 0,
                    (leaf7_0.ecx & (1 << 8)) != 0,
                    (leaf7_0.ecx & (1 << 9)) != 0,
                    (leaf7_0.ecx & (1 << 10)) != 0,
                    avx_vnni_hw,
                )
            } else {
                (false, false, false, false, false, false, false, false, false, false, false)
            };

        let ext0 = __cpuid_count(0x8000_0000, 0);
        let lzcnt = if ext0.eax >= 0x8000_0001 {
            let ext1 = __cpuid_count(0x8000_0001, 0);
            (ext1.ecx & (1 << 5)) != 0
        } else {
            false
        };

        Self {
            ssse3,
            sse4_1,
            sse4_2,
            popcnt,
            movbe,
            lzcnt,
            bmi1,
            bmi2,
            avx: avx_os_ready,
            avx2: avx_os_ready && avx2_hw,
            fma: avx_os_ready && fma_hw,
            f16c: avx_os_ready && f16c_hw,
            aesni,
            pclmulqdq,
            sha_ni,
            avx_vnni: avx_os_ready && avx_vnni_hw,
            gfni,
            adx,
            clflushopt,
            clwb,
            vaes: avx_os_ready && vaes_hw,
            vpclmulqdq: avx_os_ready && vpclmul_hw,
        }
    }
}

/// Probe hardware ISA flags and publish them to the global fast-path cache.
/// Call this in Ring 0 right after enabling `CR4.OSXSAVE` and `XCR0[2:0]`.
pub fn detect_and_init() -> HostIsa {
    let isa = HostIsa::detect_hardware();
    HOST_ISA_BITS.store(isa.to_bits(), Ordering::Release);
    isa
}

/// Return cached host ISA flags (auto-detects once on first use if not initialized yet).
#[inline]
pub fn host_isa() -> HostIsa {
    let bits = HOST_ISA_BITS.load(Ordering::Relaxed);
    if (bits & BIT_INITIALIZED) != 0 {
        HostIsa::from_bits(bits)
    } else {
        detect_and_init()
    }
}
