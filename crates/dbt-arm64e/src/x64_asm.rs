//! Zero-dependency x86_64 machine-code emitter for the bare-metal JIT/AOT backend.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg64 {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg64 {
    #[inline]
    const fn low(self) -> u8 {
        (self as u8) & 7
    }
    #[inline]
    const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
}

pub struct X64Emitter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    overflow: bool,
}

impl<'a> X64Emitter<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            overflow: false,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn is_overflow(&self) -> bool {
        self.overflow
    }

    #[inline]
    pub fn emit_u8(&mut self, b: u8) {
        if self.pos < self.buf.len() {
            self.buf[self.pos] = b;
            self.pos += 1;
        } else {
            self.overflow = true;
        }
    }

    #[inline]
    pub fn emit_u32(&mut self, v: u32) {
        if self.pos + 4 <= self.buf.len() {
            let bytes = v.to_le_bytes();
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.buf.as_mut_ptr().add(self.pos), 4);
            }
            self.pos += 4;
        } else {
            self.overflow = true;
        }
    }

    #[inline]
    pub fn emit_i32(&mut self, v: i32) {
        self.emit_u32(v as u32);
    }

    #[inline]
    pub fn emit_u64(&mut self, v: u64) {
        if self.pos + 8 <= self.buf.len() {
            let bytes = v.to_le_bytes();
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.buf.as_mut_ptr().add(self.pos), 8);
            }
            self.pos += 8;
        } else {
            self.overflow = true;
        }
    }

    #[inline]
    fn rex(&mut self, w: u8, r: u8, x: u8, b: u8) {
        let byte = 0x40 | (w << 3) | (r << 2) | (x << 1) | b;
        if byte != 0x40 {
            self.emit_u8(byte);
        }
    }

    #[inline]
    fn emit_modrm_disp(&mut self, reg_field: u8, base: Reg64, disp: i32) {
        let rm = base.low();
        let needs_sib = rm == 4; // RSP/R12
        if disp == 0 && rm != 5 {
            self.emit_u8((reg_field << 3) | rm);
            if needs_sib {
                self.emit_u8(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.emit_u8(0x40 | (reg_field << 3) | rm);
            if needs_sib {
                self.emit_u8(0x24);
            }
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_u8(0x80 | (reg_field << 3) | rm);
            if needs_sib {
                self.emit_u8(0x24);
            }
            self.emit_i32(disp);
        }
    }

    pub fn push(&mut self, r: Reg64) {
        if r.hi() != 0 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 + r.low());
    }

    pub fn pop(&mut self, r: Reg64) {
        if r.hi() != 0 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 + r.low());
    }

    pub fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    /// `call reg64` (`FF /2`)
    pub fn call_r(&mut self, reg: Reg64) {
        if reg.hi() != 0 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0xFF);
        self.emit_u8(0xD0 | reg.low());
    }

    pub fn mfence(&mut self) {
        self.emit_u8(0x0F);
        self.emit_u8(0xAE);
        self.emit_u8(0xF0);
    }

    /// `rdtscp` -> EDX:EAX = TSC, ECX = IA32_TSC_AUX
    pub fn rdtscp(&mut self) {
        self.emit_u8(0x0F);
        self.emit_u8(0x01);
        self.emit_u8(0xF9);
    }

    /// `mov dst, src` (64-bit)
    pub fn mov_rr(&mut self, dst: Reg64, src: Reg64) {
        self.rex(1, src.hi(), 0, dst.hi());
        self.emit_u8(0x89);
        self.emit_u8(0xC0 | (src.low() << 3) | dst.low());
    }

    /// `mov dst32, src32` (32-bit, zero-extends to 64-bit)
    pub fn mov32_rr(&mut self, dst: Reg64, src: Reg64) {
        self.rex(0, src.hi(), 0, dst.hi());
        self.emit_u8(0x89);
        self.emit_u8(0xC0 | (src.low() << 3) | dst.low());
    }

    /// Load 64-bit immediate into `dst` (preserving RFLAGS; uses compact imm32 forms when possible)
    pub fn mov_ri64(&mut self, dst: Reg64, imm: u64) {
        if imm <= 0xFFFF_FFFF {
            if dst.hi() != 0 {
                self.emit_u8(0x41);
            }
            self.emit_u8(0xB8 + dst.low());
            self.emit_u32(imm as u32);
        } else if (imm as i64) >= i32::MIN as i64 && (imm as i64) < 0 {
            self.rex(1, 0, 0, dst.hi());
            self.emit_u8(0xC7);
            self.emit_u8(0xC0 | dst.low());
            self.emit_i32(imm as i32);
        } else {
            self.rex(1, 0, 0, dst.hi());
            self.emit_u8(0xB8 + dst.low());
            self.emit_u64(imm);
        }
    }

    /// `mov dst, [base + disp]` (64-bit)
    pub fn mov_rm(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(1, dst.hi(), 0, base.hi());
        self.emit_u8(0x8B);
        self.emit_modrm_disp(dst.low(), base, disp);
    }

    /// `mov dst32, [base + disp]` (32-bit zero-extended)
    pub fn mov32_rm(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(0, dst.hi(), 0, base.hi());
        self.emit_u8(0x8B);
        self.emit_modrm_disp(dst.low(), base, disp);
    }

    /// `movzx dst32, byte ptr [base + disp]`
    pub fn movzx8_rm(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(0, dst.hi(), 0, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_disp(dst.low(), base, disp);
    }

    /// `movzx dst32, word ptr [base + disp]`
    pub fn movzx16_rm(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(0, dst.hi(), 0, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_disp(dst.low(), base, disp);
    }

    /// `movsx dst64, byte ptr [base + disp]`
    pub fn movsx8_rm(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(1, dst.hi(), 0, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_modrm_disp(dst.low(), base, disp);
    }

    /// `movsx dst64, word ptr [base + disp]`
    pub fn movsx16_rm(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(1, dst.hi(), 0, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_modrm_disp(dst.low(), base, disp);
    }

    /// `movsxd dst64, dword ptr [base + disp]`
    pub fn movsxd_rm(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(1, dst.hi(), 0, base.hi());
        self.emit_u8(0x63);
        self.emit_modrm_disp(dst.low(), base, disp);
    }

    /// `mov word ptr [base + disp], src16`
    pub fn mov16_mr(&mut self, base: Reg64, disp: i32, src: Reg64) {
        self.emit_u8(0x66);
        self.rex(0, src.hi(), 0, base.hi());
        self.emit_u8(0x89);
        self.emit_modrm_disp(src.low(), base, disp);
    }

    /// `mov [base + disp], src` (64-bit)
    pub fn mov_mr(&mut self, base: Reg64, disp: i32, src: Reg64) {
        self.rex(1, src.hi(), 0, base.hi());
        self.emit_u8(0x89);
        self.emit_modrm_disp(src.low(), base, disp);
    }

    /// `mov [base + disp], src32` (32-bit)
    pub fn mov32_mr(&mut self, base: Reg64, disp: i32, src: Reg64) {
        self.rex(0, src.hi(), 0, base.hi());
        self.emit_u8(0x89);
        self.emit_modrm_disp(src.low(), base, disp);
    }

    /// `mov byte ptr [base + disp], src8`
    pub fn mov8_mr(&mut self, base: Reg64, disp: i32, src: Reg64) {
        // Ensure REX prefix if src is RSP/RBP/RSI/RDI (4..7) or extended
        let need_rex = (src as u8) >= 4 || base.hi() != 0;
        if need_rex {
            self.emit_u8(0x40 | (src.hi() << 2) | base.hi());
        }
        self.emit_u8(0x88);
        self.emit_modrm_disp(src.low(), base, disp);
    }

    /// `add dst, src` (64-bit or 32-bit)
    pub fn add_rr(&mut self, dst: Reg64, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), src.hi(), 0, dst.hi());
        self.emit_u8(0x01);
        self.emit_u8(0xC0 | (src.low() << 3) | dst.low());
    }

    /// `sub dst, src` (64-bit or 32-bit)
    pub fn sub_rr(&mut self, dst: Reg64, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), src.hi(), 0, dst.hi());
        self.emit_u8(0x29);
        self.emit_u8(0xC0 | (src.low() << 3) | dst.low());
    }

    /// `adc dst, src` (64-bit or 32-bit)
    pub fn adc_rr(&mut self, dst: Reg64, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), src.hi(), 0, dst.hi());
        self.emit_u8(0x11);
        self.emit_u8(0xC0 | (src.low() << 3) | dst.low());
    }

    /// `sbb dst, src` (64-bit or 32-bit)
    pub fn sbb_rr(&mut self, dst: Reg64, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), src.hi(), 0, dst.hi());
        self.emit_u8(0x19);
        self.emit_u8(0xC0 | (src.low() << 3) | dst.low());
    }

    /// `cmc` (complement CF)
    pub fn cmc(&mut self) {
        self.emit_u8(0xF5);
    }

    /// `and dst, src`
    pub fn and_rr(&mut self, dst: Reg64, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), src.hi(), 0, dst.hi());
        self.emit_u8(0x21);
        self.emit_u8(0xC0 | (src.low() << 3) | dst.low());
    }

    /// `or dst, src`
    pub fn or_rr(&mut self, dst: Reg64, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), src.hi(), 0, dst.hi());
        self.emit_u8(0x09);
        self.emit_u8(0xC0 | (src.low() << 3) | dst.low());
    }

    /// `xor dst, src`
    pub fn xor_rr(&mut self, dst: Reg64, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), src.hi(), 0, dst.hi());
        self.emit_u8(0x31);
        self.emit_u8(0xC0 | (src.low() << 3) | dst.low());
    }

    /// `shl dst, imm8` (64-bit)
    pub fn shl_ri(&mut self, dst: Reg64, imm: u8) {
        self.rex(1, 0, 0, dst.hi());
        self.emit_u8(0xC1);
        self.emit_u8(0xE0 | dst.low());
        self.emit_u8(imm);
    }

    /// `shr dst, imm8` (64-bit logical right shift)
    pub fn shr_ri(&mut self, dst: Reg64, imm: u8) {
        self.rex(1, 0, 0, dst.hi());
        self.emit_u8(0xC1);
        self.emit_u8(0xE8 | dst.low());
        self.emit_u8(imm);
    }

    /// `sar dst, imm8` (64-bit arithmetic right shift)
    pub fn sar_ri(&mut self, dst: Reg64, imm: u8) {
        self.rex(1, 0, 0, dst.hi());
        self.emit_u8(0xC1);
        self.emit_u8(0xF8 | dst.low());
        self.emit_u8(imm);
    }

    /// `ror dst, imm8` (64-bit or 32-bit rotate right)
    pub fn ror_ri(&mut self, dst: Reg64, imm: u8, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, dst.hi());
        self.emit_u8(0xC1);
        self.emit_u8(0xC8 | dst.low());
        self.emit_u8(imm);
    }

    /// `lzcnt dst, src` (x86-64-v3 baseline, 64-bit or 32-bit)
    pub fn lzcnt_rr(&mut self, dst: Reg64, src: Reg64, is_64: bool) {
        self.emit_u8(0xF3);
        self.rex(u8::from(is_64), dst.hi(), 0, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBD);
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
    }

    /// `bswap dst` (64-bit or 32-bit byte-reverse for ARM64 `REV`/`REV32`)
    pub fn bswap_r(&mut self, dst: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, dst.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xC8 + dst.low());
    }

    /// `imul dst, src` (64-bit or 32-bit)
    pub fn imul_rr(&mut self, dst: Reg64, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), dst.hi(), 0, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
    }

    /// Unsigned 64x64->128 multiply: `RDX:RAX = RAX * src`
    pub fn mul_r64(&mut self, src: Reg64) {
        self.rex(1, 0, 0, src.hi());
        self.emit_u8(0xF7);
        self.emit_u8(0xE0 | src.low());
    }

    /// Signed 64x64->128 multiply: `RDX:RAX = RAX * src`
    pub fn imul_r64(&mut self, src: Reg64) {
        self.rex(1, 0, 0, src.hi());
        self.emit_u8(0xF7);
        self.emit_u8(0xE8 | src.low());
    }

    /// `not dst`
    pub fn not_r(&mut self, dst: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, dst.hi());
        self.emit_u8(0xF7);
        self.emit_u8(0xD0 | dst.low());
    }

    /// `neg dst`
    pub fn neg_r(&mut self, dst: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, dst.hi());
        self.emit_u8(0xF7);
        self.emit_u8(0xD8 | dst.low());
    }

    /// `inc dst`
    pub fn inc_r(&mut self, dst: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, dst.hi());
        self.emit_u8(0xFF);
        self.emit_u8(0xC0 | dst.low());
    }

    /// Variable shifts by CL: `shl/shr/sar/ror dst, cl`
    pub fn shl_cl(&mut self, dst: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, dst.hi());
        self.emit_u8(0xD3);
        self.emit_u8(0xE0 | dst.low());
    }

    pub fn shr_cl(&mut self, dst: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, dst.hi());
        self.emit_u8(0xD3);
        self.emit_u8(0xE8 | dst.low());
    }

    pub fn sar_cl(&mut self, dst: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, dst.hi());
        self.emit_u8(0xD3);
        self.emit_u8(0xF8 | dst.low());
    }

    pub fn ror_cl(&mut self, dst: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, dst.hi());
        self.emit_u8(0xD3);
        self.emit_u8(0xC8 | dst.low());
    }

    /// `cqo` (sign-extend RAX into RDX:RAX) or `cdq` (sign-extend EAX into EDX:EAX)
    pub fn sign_ext_ax_dx(&mut self, is_64: bool) {
        if is_64 {
            self.emit_u8(0x48);
        }
        self.emit_u8(0x99);
    }

    /// Unsigned divide `RDX:RAX / src` -> `RAX` quotient, `RDX` remainder
    pub fn div_r(&mut self, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, src.hi());
        self.emit_u8(0xF7);
        self.emit_u8(0xF0 | src.low());
    }

    /// Signed divide `RDX:RAX / src` -> `RAX` quotient, `RDX` remainder
    pub fn idiv_r(&mut self, src: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), 0, 0, src.hi());
        self.emit_u8(0xF7);
        self.emit_u8(0xF8 | src.low());
    }

    /// `lock cmpxchg [base], src` (compares `[base]` with `RAX`; if equal stores `src` and sets ZF=1, else loads `[base]` into `RAX` and sets ZF=0)
    pub fn lock_cmpxchg_mr(&mut self, base: Reg64, src: Reg64, is_64: bool) {
        self.emit_u8(0xF0); // LOCK prefix
        self.rex(u8::from(is_64), src.hi(), 0, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB1);
        self.emit_modrm_disp(src.low(), base, 0);
    }

    /// `lock cmpxchg [base], src` for 1, 2, 4, or 8 bytes (hardware-atomic across all SMP cores).
    pub fn lock_cmpxchg_mr_size(&mut self, base: Reg64, src: Reg64, size_bytes: u8) {
        match size_bytes {
            1 => {
                self.emit_u8(0xF0);
                let rex = 0x40 | (src.hi() << 2) | base.hi();
                if rex != 0x40 || (src as u8) >= 4 {
                    self.emit_u8(rex);
                }
                self.emit_u8(0x0F);
                self.emit_u8(0xB0);
                self.emit_modrm_disp(src.low(), base, 0);
            }
            2 => {
                self.emit_u8(0x66);
                self.emit_u8(0xF0);
                if src.hi() != 0 || base.hi() != 0 {
                    self.rex(0, src.hi(), 0, base.hi());
                }
                self.emit_u8(0x0F);
                self.emit_u8(0xB1);
                self.emit_modrm_disp(src.low(), base, 0);
            }
            4 => self.lock_cmpxchg_mr(base, src, false),
            _ => self.lock_cmpxchg_mr(base, src, true),
        }
    }

    /// `lock cmpxchg16b [base]`: atomically compares `[base]` (128-bit) with `RDX:RAX`;
    /// if equal stores `RCX:RBX` and sets ZF=1, else loads `[base]` into `RDX:RAX` and sets ZF=0.
    pub fn lock_cmpxchg16b_m(&mut self, base: Reg64) {
        self.emit_u8(0xF0); // LOCK
        self.rex(1, 0, 0, base.hi()); // REX.W (+ REX.B if base >= R8)
        self.emit_u8(0x0F);
        self.emit_u8(0xC7);
        self.emit_modrm_disp(1, base, 0); // /1 = CMPXCHG16B
    }

    /// Conditional short jump backwards to `target_pos` (`cc = 0x5` for JNE).
    pub fn jcc_rel8_to(&mut self, cc: u8, target_pos: usize) {
        self.emit_u8(0x70 | (cc & 0xF));
        let disp = (target_pos as isize) - ((self.len() + 1) as isize);
        self.emit_u8((disp as i8) as u8);
    }

    /// `lock xadd [base], src` (atomically adds `src` to `[base]` and returns old `[base]` in `src`)
    pub fn lock_xadd_mr(&mut self, base: Reg64, src: Reg64, is_64: bool) {
        self.emit_u8(0xF0);
        self.rex(u8::from(is_64), src.hi(), 0, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xC1);
        self.emit_modrm_disp(src.low(), base, 0);
    }

    /// `xchg [base], src` (implicitly atomic on x86_64: 1/2/4/8 bytes)
    pub fn xchg_mr_size(&mut self, base: Reg64, src: Reg64, size_bytes: u8) {
        match size_bytes {
            1 => {
                let need_rex = (src as u8) >= 4 || base.hi() != 0;
                if need_rex {
                    self.emit_u8(0x40 | (src.hi() << 2) | base.hi());
                }
                self.emit_u8(0x86);
                self.emit_modrm_disp(src.low(), base, 0);
            }
            2 => {
                self.emit_u8(0x66);
                self.rex(0, src.hi(), 0, base.hi());
                self.emit_u8(0x87);
                self.emit_modrm_disp(src.low(), base, 0);
            }
            4 => {
                self.rex(0, src.hi(), 0, base.hi());
                self.emit_u8(0x87);
                self.emit_modrm_disp(src.low(), base, 0);
            }
            _ => {
                self.rex(1, src.hi(), 0, base.hi());
                self.emit_u8(0x87);
                self.emit_modrm_disp(src.low(), base, 0);
            }
        }
    }

    /// `movdqu xmm_dst, [base + disp]` (128-bit unaligned SIMD load, xmm 0..7)
    pub fn movdqu_xm(&mut self, xmm: u8, base: Reg64, disp: i32) {
        self.emit_u8(0xF3);
        if base.hi() != 0 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x6F);
        self.emit_modrm_disp(xmm & 7, base, disp);
    }

    /// `movdqu [base + disp], xmm_src` (128-bit unaligned SIMD store, xmm 0..7)
    pub fn movdqu_mx(&mut self, base: Reg64, disp: i32, xmm: u8) {
        self.emit_u8(0xF3);
        if base.hi() != 0 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x7F);
        self.emit_modrm_disp(xmm & 7, base, disp);
    }

    /// Scalar SSE load: `movss`/`movsd xmm, [base + disp]` (zeroes upper bits of xmm)
    pub fn movs_xm(&mut self, is_f64: bool, xmm: u8, base: Reg64, disp: i32) {
        self.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
        if base.hi() != 0 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_modrm_disp(xmm & 7, base, disp);
    }

    /// Scalar SSE reg-reg op (`0x58`=add, `0x5C`=sub, `0x59`=mul, `0x5E`=div, `0x51`=sqrt)
    pub fn sses_xx(&mut self, is_f64: bool, op2: u8, dst: u8, src: u8) {
        self.emit_u8(if is_f64 { 0xF2 } else { 0xF3 });
        self.emit_u8(0x0F);
        self.emit_u8(op2);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// Packed SSE2 FP reg-reg op (`0x58`=addps/pd, `0x5C`=subps/pd, `0x59`=mulps/pd, `0x5E`=divps/pd, `0x51`=sqrtps/pd)
    pub fn sse_fp_xx(&mut self, is_f64: bool, op2: u8, dst: u8, src: u8) {
        if is_f64 {
            self.emit_u8(0x66);
        }
        self.emit_u8(0x0F);
        self.emit_u8(op2);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// Packed SSE2 integer reg-reg op (`66 0F <op2> modrm`, e.g. `0xD5`=pmullw, `0xDA`=pminub, `0xDE`=pmaxub, `0xEA`=pminsw, `0xEE`=pmaxsw)
    pub fn sse2_xx(&mut self, op2: u8, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(op2);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// Packed SSE4.1 `66 0F 38 <op3> modrm` (e.g. `0x38..0x3F`=pmin/pmax, `0x40`=pmulld, `0x29`=pcmpeqq)
    pub fn sse41_38_xx(&mut self, op3: u8, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x38);
        self.emit_u8(op3);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `pxor xmm_dst, xmm_src` (128-bit SIMD XOR, xmm 0..7)
    pub fn pxor_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0xEF);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `por xmm_dst, xmm_src` (128-bit SIMD OR, xmm 0..7)
    pub fn por_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0xEB);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `pand xmm_dst, xmm_src` (128-bit SIMD AND)
    pub fn pand_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0xDB);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `paddd xmm_dst, xmm_src` (4x32-bit SIMD integer add)
    pub fn paddd_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0xFE);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `punpcklbw / punpckhbw / punpcklwd / punpckhwd` (op2 = 0x60, 0x68, 0x61, 0x69)
    pub fn punpck_xx(&mut self, op2: u8, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(op2);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `movdqa xmm_dst, xmm_src`
    pub fn movdqa_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x6F);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `pminub xmm_dst, xmm_src` (unsigned byte minimum)
    pub fn pminub_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0xDA);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `pmaxub xmm_dst, xmm_src` (unsigned byte maximum)
    pub fn pmaxub_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0xDE);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `pcmpeqb xmm_dst, xmm_src` (byte compare equal)
    pub fn pcmpeqb_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x74);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `pshufd xmm_dst, xmm_src, imm8`
    pub fn pshufd_xxi(&mut self, dst: u8, src: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x70);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit_u8(imm);
    }

    /// `psrlq xmm_dst, imm8`
    pub fn psrlq_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x73);
        self.emit_u8(0xD0 | (dst & 7));
        self.emit_u8(imm);
    }

    /// `psllw xmm_dst, imm8`
    pub fn psllw_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x71);
        self.emit_u8(0xF0 | (dst & 7));
        self.emit_u8(imm);
    }

    /// `pslld xmm_dst, imm8`
    pub fn pslld_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x72);
        self.emit_u8(0xF0 | (dst & 7));
        self.emit_u8(imm);
    }

    /// `psllq xmm_dst, imm8`
    pub fn psllq_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x73);
        self.emit_u8(0xF0 | (dst & 7));
        self.emit_u8(imm);
    }

    /// `psrlw xmm_dst, imm8`
    pub fn psrlw_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x71);
        self.emit_u8(0xD0 | (dst & 7));
        self.emit_u8(imm);
    }

    /// `psrld xmm_dst, imm8`
    pub fn psrld_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x72);
        self.emit_u8(0xD0 | (dst & 7));
        self.emit_u8(imm);
    }

    /// `psraw xmm_dst, imm8`
    pub fn psraw_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x71);
        self.emit_u8(0xE0 | (dst & 7));
        self.emit_u8(imm);
    }

    /// `psrad xmm_dst, imm8`
    pub fn psrad_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x72);
        self.emit_u8(0xE0 | (dst & 7));
        self.emit_u8(imm);
    }

    /// `pshufb xmm_dst, xmm_src` (SSSE3: 66 0F 38 00 /r)
    pub fn pshufb_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x38);
        self.emit_u8(0x00);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `paddusb xmm_dst, xmm_src` (SSE2: 66 0F DC /r)
    pub fn paddusb_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0xDC);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `movq xmm_dst, r64_src` (66 REX.W 0F 6E /r)
    pub fn movq_xr(&mut self, dst: u8, src: Reg64) {
        self.emit_u8(0x66);
        self.rex(1, 0, 0, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | src.low());
    }

    /// `punpcklqdq xmm_dst, xmm_src` (66 0F 6C /r)
    pub fn punpcklqdq_xx(&mut self, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x6C);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// Generic 2-byte SSE2 register-register op: `66 0F <op> /r`
    pub fn sse2_op_xx(&mut self, op: u8, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(op);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `ucomiss xmm_dst, xmm_src` (`0F 2E /r`) or `ucomisd` (`66 0F 2E /r`).
    pub fn ucomis_xx(&mut self, is_64: bool, dst: u8, src: u8) {
        if is_64 {
            self.emit_u8(0x66);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x2E);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `cvtss2sd xmm_dst, xmm_src` (`F3 0F 5A /r`, `from_64=false`) or
    /// `cvtsd2ss xmm_dst, xmm_src` (`F2 0F 5A /r`, `from_64=true`).
    pub fn cvts_xx(&mut self, from_64: bool, dst: u8, src: u8) {
        self.emit_u8(if from_64 { 0xF2 } else { 0xF3 });
        self.emit_u8(0x0F);
        self.emit_u8(0x5A);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `pandn xmm_dst, xmm_src` (`dst = (~dst) & src`)
    pub fn pandn_xx(&mut self, dst: u8, src: u8) {
        self.sse2_op_xx(0xDF, dst, src);
    }

    /// `palignr xmm_dst, xmm_src, imm8` (SSSE3: 66 0F 3A 0F /r ib)
    pub fn palignr_xxi(&mut self, dst: u8, src: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x3A);
        self.emit_u8(0x0F);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit_u8(imm);
    }

    /// `psrldq xmm_dst, imm8` (SSE2 byte shift right: 66 0F 73 /3 ib)
    pub fn psrldq_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x73);
        self.emit_u8(0xD8 | (dst & 7));
        self.emit_u8(imm);
    }

    /// `movq r64_dst, xmm_src` (66 REX.W 0F 7E /r)
    pub fn movq_rx(&mut self, dst: Reg64, xmm: u8) {
        self.emit_u8(0x66);
        self.rex(1, (xmm >> 3) & 1, 0, dst.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_u8(0xC0 | ((xmm & 7) << 3) | dst.low());
    }

    /// `movd r32_dst, xmm_src`
    pub fn movd_rx(&mut self, dst: Reg64, xmm: u8) {
        self.emit_u8(0x66);
        self.rex(0, 0, 0, dst.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_u8(0xC0 | ((xmm & 7) << 3) | dst.low());
    }

    /// 3-byte VEX prefix (`0xC4`).
    /// - `mmmmm`: `1` = `0F`, `2` = `0F38`, `3` = `0F3A`
    /// - `pp`: `0` = none, `1` = `66`, `2` = `F3`, `3` = `F2`
    #[inline]
    fn vex3(&mut self, r_hi: u8, x_hi: u8, b_hi: u8, mmmmm: u8, w: u8, vvvv: u8, l: u8, pp: u8) {
        self.emit_u8(0xC4);
        let b1 = ((1 ^ (r_hi & 1)) << 7)
            | ((1 ^ (x_hi & 1)) << 6)
            | ((1 ^ (b_hi & 1)) << 5)
            | (mmmmm & 0x1F);
        let b2 = ((w & 1) << 7) | (((!vvvv) & 0xF) << 3) | ((l & 1) << 2) | (pp & 0x3);
        self.emit_u8(b1);
        self.emit_u8(b2);
    }

    /// BMI1 `andn dst, inv_src, src`: `dst = (~inv_src) & src` (`VEX.LZ.0F38.W0/W1 F2 /r`).
    /// Sets SF/ZF and clears CF/OF identically to ARM64 `BICS`.
    pub fn andn_rrr(&mut self, dst: Reg64, inv_src: Reg64, src: Reg64, is_64: bool) {
        self.vex3(dst.hi(), 0, src.hi(), 2, u8::from(is_64), inv_src as u8, 0, 0);
        self.emit_u8(0xF2);
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
    }

    /// BMI2 `shlx dst, src, count` (`VEX.LZ.66.0F38.W0/W1 F7 /r`, flags unaffected).
    pub fn shlx_rrr(&mut self, dst: Reg64, src: Reg64, count: Reg64, is_64: bool) {
        self.vex3(dst.hi(), 0, src.hi(), 2, u8::from(is_64), count as u8, 0, 1);
        self.emit_u8(0xF7);
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
    }

    /// BMI2 `sarx dst, src, count` (`VEX.LZ.F3.0F38.W0/W1 F7 /r`, flags unaffected).
    pub fn sarx_rrr(&mut self, dst: Reg64, src: Reg64, count: Reg64, is_64: bool) {
        self.vex3(dst.hi(), 0, src.hi(), 2, u8::from(is_64), count as u8, 0, 2);
        self.emit_u8(0xF7);
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
    }

    /// BMI2 `shrx dst, src, count` (`VEX.LZ.F2.0F38.W0/W1 F7 /r`, flags unaffected).
    pub fn shrx_rrr(&mut self, dst: Reg64, src: Reg64, count: Reg64, is_64: bool) {
        self.vex3(dst.hi(), 0, src.hi(), 2, u8::from(is_64), count as u8, 0, 3);
        self.emit_u8(0xF7);
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
    }

    /// BMI2 `rorx dst, src, imm8` (`VEX.LZ.F2.0F3A.W0/W1 F0 /r ib`, flags unaffected).
    pub fn rorx_rri(&mut self, dst: Reg64, src: Reg64, imm: u8, is_64: bool) {
        self.vex3(dst.hi(), 0, src.hi(), 3, u8::from(is_64), 0, 0, 3);
        self.emit_u8(0xF0);
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
        self.emit_u8(imm);
    }

    /// BMI2 `bzhi dst, src, idx` (`VEX.LZ.0F38.W0/W1 F5 /r`, zeroes bits `>= idx`).
    pub fn bzhi_rrr(&mut self, dst: Reg64, src: Reg64, idx: Reg64, is_64: bool) {
        self.vex3(dst.hi(), 0, src.hi(), 2, u8::from(is_64), idx as u8, 0, 0);
        self.emit_u8(0xF5);
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
    }

    /// FMA3 scalar 213 op (`VEX.LIG.66.0F38.W0/W1 <op> /r`):
    /// - `0xA9`: `VFMADD213SS/SD`  `dst = +(src2 * dst) + src3`
    /// - `0xAB`: `VFMSUB213SS/SD`  `dst = +(src2 * dst) - src3`
    /// - `0xAD`: `VFNMADD213SS/SD` `dst = -(src2 * dst) + src3`
    /// - `0xAF`: `VFNMSUB213SS/SD` `dst = -(src2 * dst) - src3`
    pub fn vfma213s_xxx(&mut self, op: u8, is_f64: bool, dst: u8, src2: u8, src3: u8) {
        self.vex3((dst >> 3) & 1, 0, (src3 >> 3) & 1, 2, u8::from(is_f64), src2 & 0xF, 0, 1);
        self.emit_u8(op);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src3 & 7));
    }

    /// FMA3 packed 128-bit 213 op (`VEX.128.66.0F38.W0/W1 <op> /r`):
    /// - `0xA8`: `VFMADD213PS/PD`  `dst = +(src2 * dst) + src3`
    /// - `0xAC`: `VFNMADD213PS/PD` `dst = -(src2 * dst) + src3`
    pub fn vfma213p_xxx(&mut self, op: u8, is_f64: bool, dst: u8, src2: u8, src3: u8) {
        self.vex3((dst >> 3) & 1, 0, (src3 >> 3) & 1, 2, u8::from(is_f64), src2 & 0xF, 0, 1);
        self.emit_u8(op);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src3 & 7));
    }

    /// AES-NI `aesimc` (`0xDB`), `aesenc` (`0xDC`), `aesenclast` (`0xDD`),
    /// `aesdec` (`0xDE`), `aesdeclast` (`0xDF`): `66 0F 38 <op> /r`.
    pub fn aes_xx(&mut self, op: u8, dst: u8, src: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x38);
        self.emit_u8(op);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// PCLMULQDQ `pclmulqdq xmm_dst, xmm_src, imm8` (`66 0F 3A 44 /r ib`).
    pub fn pclmulqdq_xxi(&mut self, dst: u8, src: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x3A);
        self.emit_u8(0x44);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit_u8(imm);
    }

    /// GFNI `gf2p8affineqb xmm_dst, xmm_src, imm8` (`66 0F 3A CE /r ib`).
    pub fn gf2p8affineqb_xxi(&mut self, dst: u8, src: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x3A);
        self.emit_u8(0xCE);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit_u8(imm);
    }

    /// AVX-VNNI `vpdpbusd xmm_dst, xmm_src1_u8, xmm_src2_i8` (`VEX.128.66.0F38.W0 50 /r`).
    pub fn vpdpbusd_xxx(&mut self, dst: u8, src1_u8: u8, src2_i8: u8) {
        self.vex3((dst >> 3) & 1, 0, (src2_i8 >> 3) & 1, 2, 0, src1_u8 & 0xF, 0, 1);
        self.emit_u8(0x50);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2_i8 & 7));
    }

    /// `psubd xmm_dst, xmm_src` (4x32-bit SIMD integer sub: `66 0F FA /r`).
    pub fn psubd_xx(&mut self, dst: u8, src: u8) {
        self.sse2_op_xx(0xFA, dst, src);
    }

    /// `paddb xmm_dst, xmm_src` (16x8-bit SIMD integer add: `66 0F FC /r`).
    pub fn paddb_xx(&mut self, dst: u8, src: u8) {
        self.sse2_op_xx(0xFC, dst, src);
    }

    /// `shufps xmm_dst, xmm_src, imm8` (`0F C6 /r ib`).
    pub fn shufps_xxi(&mut self, dst: u8, src: u8, imm: u8) {
        self.emit_u8(0x0F);
        self.emit_u8(0xC6);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit_u8(imm);
    }

    /// `pslldq xmm_dst, imm8` (`66 0F 73 /7 ib`).
    pub fn pslldq_xi(&mut self, dst: u8, imm: u8) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x73);
        self.emit_u8(0xF8 | (dst & 7));
        self.emit_u8(imm);
    }

    /// SHA-NI 3-byte `0F 38 <op> /r`:
    /// `0xC8`=sha1nexte, `0xC9`=sha1msg1, `0xCA`=sha1msg2,
    /// `0xCB`=sha256rnds2 (`<xmm0>`), `0xCC`=sha256msg1, `0xCD`=sha256msg2.
    pub fn sha_38_xx(&mut self, op: u8, dst: u8, src: u8) {
        self.emit_u8(0x0F);
        self.emit_u8(0x38);
        self.emit_u8(op);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// SHA-NI `sha1rnds4 xmm_dst, xmm_src, imm8` (`0F 3A CC /r ib`).
    pub fn sha1rnds4_xxi(&mut self, dst: u8, src: u8, imm: u8) {
        self.emit_u8(0x0F);
        self.emit_u8(0x3A);
        self.emit_u8(0xCC);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit_u8(imm);
    }

    /// Emit `jcc rel8` returning the offset of the rel8 byte to patch later.
    pub fn jcc_rel8_placeholder(&mut self, cc: u8) -> usize {
        self.emit_u8(0x70 | (cc & 0xF));
        let off = self.pos;
        self.emit_u8(0);
        off
    }

    /// Emit `jmp rel8` returning the offset of the rel8 byte to patch later.
    pub fn jmp_rel8_placeholder(&mut self) -> usize {
        self.emit_u8(0xEB);
        let off = self.pos;
        self.emit_u8(0);
        off
    }

    /// Patch a rel8 jump placeholder to target the current `self.pos`.
    pub fn patch_rel8_here(&mut self, placeholder_off: usize) {
        let rel = (self.pos as isize) - ((placeholder_off + 1) as isize);
        if placeholder_off < self.buf.len() {
            self.buf[placeholder_off] = (rel as i8) as u8;
        }
    }

    /// Current byte offset in the code buffer.
    pub fn current_pos(&self) -> usize {
        self.pos
    }

    /// Emit `jcc rel32` to a previously recorded `target_pos`.
    pub fn jcc_rel32_to(&mut self, cc: u8, target_pos: usize) {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | (cc & 0xF));
        let rel = (target_pos as isize) - ((self.pos + 4) as isize);
        self.emit_i32(rel as i32);
    }

    /// `dec dword ptr [base + disp]` (`FF /1`) — updates ZF/SF/OF for chain-budget gating.
    pub fn dec_m32(&mut self, base: Reg64, disp: i32) {
        if base.hi() != 0 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0xFF);
        self.emit_modrm_disp(1, base, disp);
    }

    /// Emit 5-byte NOP placeholder for direct block chaining (`jmp rel32` patch site)
    pub fn emit_chain_placeholder(&mut self) -> usize {
        let off = self.pos;
        for _ in 0..5 {
            self.emit_u8(0x90);
        }
        off
    }

    /// Emit a budget-gated 5-byte direct-chain placeholder:
    /// `dec dword ptr [rbx + budget_off]; jle skip; <5B NOP/JMP rel32>; skip:`
    pub fn emit_chain_placeholder_with_budget(&mut self, budget_off: i32) -> usize {
        self.dec_m32(Reg64::Rbx, budget_off);
        let skip = self.jcc_rel8_placeholder(0xE); // JLE (budget <= 0)
        let patch_off = self.emit_chain_placeholder();
        self.patch_rel8_here(skip);
        patch_off
    }

    /// `and dst64, sign_ext(imm32)` (`REX.W 81 /4 id`)
    pub fn and_ri32(&mut self, dst: Reg64, imm: i32) {
        self.rex(1, 0, 0, dst.hi());
        self.emit_u8(0x81);
        self.emit_u8(0xE0 | dst.low());
        self.emit_i32(imm);
    }

    /// `cmp qword ptr [base + disp], reg` (`REX.W 39 /r`)
    pub fn cmp_mr(&mut self, base: Reg64, disp: i32, reg: Reg64) {
        self.rex(1, reg.hi(), 0, base.hi());
        self.emit_u8(0x39);
        self.emit_modrm_disp(reg.low(), base, disp);
    }

    /// `jmp qword ptr [base + disp]` (`FF /4`)
    pub fn jmp_m(&mut self, base: Reg64, disp: i32) {
        if base.hi() != 0 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0xFF);
        self.emit_modrm_disp(4, base, disp);
    }

    /// `test r, r` (64-bit or 32-bit)
    pub fn test_rr(&mut self, a: Reg64, b: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), b.hi(), 0, a.hi());
        self.emit_u8(0x85);
        self.emit_u8(0xC0 | (b.low() << 3) | a.low());
    }

    /// `setcc reg8` (does NOT modify RFLAGS)
    pub fn setcc_r8(&mut self, cc: u8, dst: Reg64) {
        let need_rex = (dst as u8) >= 4;
        if need_rex {
            self.emit_u8(0x40 | dst.hi());
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x90 | (cc & 0xF));
        self.emit_u8(0xC0 | dst.low());
    }

    /// `movzx dst64, src8`
    pub fn movzx8_rr(&mut self, dst: Reg64, src: Reg64) {
        self.rex(1, dst.hi(), 0, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
    }

    /// `cmovcc dst, src` (64-bit)
    pub fn cmovcc_rr(&mut self, cc: u8, dst: Reg64, src: Reg64) {
        self.rex(1, dst.hi(), 0, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x40 | (cc & 0xF));
        self.emit_u8(0xC0 | (dst.low() << 3) | src.low());
    }

    /// `bt reg, imm8` (copies bit `imm8` into CF)
    pub fn bt_ri(&mut self, reg: Reg64, bit: u8) {
        self.rex(1, 0, 0, reg.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBA);
        self.emit_u8(0xE0 | reg.low());
        self.emit_u8(bit);
    }

    /// `cmp reg, imm32` (64-bit)
    pub fn cmp_ri32(&mut self, reg: Reg64, imm: i32) {
        self.rex(1, 0, 0, reg.hi());
        self.emit_u8(0x81);
        self.emit_u8(0xF8 | reg.low());
        self.emit_i32(imm);
    }

    /// `cmp a, b` (64-bit or 32-bit)
    pub fn cmp_rr(&mut self, a: Reg64, b: Reg64, is_64: bool) {
        self.rex(u8::from(is_64), b.hi(), 0, a.hi());
        self.emit_u8(0x39);
        self.emit_u8(0xC0 | (b.low() << 3) | a.low());
    }
}
