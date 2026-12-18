//! Direct Execlist RCS0. Only monitor-generated kernels run here. The private
//! PPGTT maps validated guest pages only in two bounded windows. GOP,
//! ring, LRC and page tables remain outside its leaf mappings.
//!
//! DMA arena offsets, hex, half-open. GuC firmware itself is external.
//! 000000..001000 RSA, 010000..020000 log, 020000..030000 ADS,
//! 040000..044000 CTB, 050000..051000 HWCONFIG,
//! 100000..110000 BCS A/B, 110000..111000 ring, 120000..121000 output,
//! 140000..148000 BLT scratch, 150000..158000 PFN sort,
//! 180000..1c0000 RCS probe LRC, 1c0000..1c1000 probe ring,
//! 200000..287000 BCS tables (5-level), 290000..295000 RCS tables (5-level),
//! 298000..2a8000 RT PTs, 2a8000..2b8000 texture PTs, 2b8000..2bc000 PFNs,
//! 300000..340000 RCS A, 340000..380000 B, 380000..381000 ring,
//! 381000..382000 fence, 390000..3a0000 state, 3a0000..3b0000 ISA,
//! 3b0000..3b1000 vertices, 3c0000..3c4000 RT, 3d0000..3d4000 texture.
//! High GGTT 10300000..10382000 aliases only A, B, ring and fence.
use super::*;
use xe2_airc::{
    KernelBlob, builtin_a8_glyph_ps, builtin_passthrough_vs, builtin_solid_color_ps,
    builtin_textured_tinted_ps,
};
const TABLE: u64 = 0x290000;
const A: u64 = 0x300000;
const SLOT: usize = 0x40000;
const RING: u64 = 0x380000;
const FENCE: u64 = 0x381000;
const STATE: u64 = 0x390000;
const ISA: u64 = 0x3a0000;
const VB: u64 = 0x3b0000;
const RT: u64 = 0x3c0000;
const TEX: u64 = 0x3d0000;
const GGTT: u32 = 0x10300000;
const RING_VA: u32 = GGTT + 0x80000;
const FENCE_VA: u32 = GGTT + 0x81000;
const BASE: u32 = 0x10000;
const fn va(off: u64) -> u32 {
    BASE + (off - STATE) as u32
}
const SIDE: usize = 64;
const PIXELS: usize = SIDE * SIDE;
static RCS_3D_READY: AtomicBool = AtomicBool::new(false);
const RT_PT: u64 = 0x298000;
const TEX_PT: u64 = 0x2a8000;
const PFNS: u64 = 0x2b8000;
const RCS_RT_VA: u32 = 0x0400_0000;
const RCS_TEX_VA: u32 = 0x0800_0000;
const WINDOW: usize = 32 << 20;
const PT_BYTES: usize = WINDOW / 4096 * 8;
static RCS_TEX_READY: AtomicBool = AtomicBool::new(false);
static RCS_BLEND_READY: AtomicBool = AtomicBool::new(false);
static RCS_A8_READY: AtomicBool = AtomicBool::new(false);
static RCS_BGR10_READY: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SurfFmt {
    Bgra8,   // 0x0c0: B8G8R8A8_UNORM
    Rgba8,   // 0x0c7: R8G8B8A8_UNORM
    Bgr10A2, // 0x0d1: B10G10R10A2_UNORM (B[9:0], G[19:10], R[29:20], A[31:30])
    A8,      // 0x144: A8_UNORM
}

static LAST_RCS_FAIL: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
static RCS_TO_FENCE: AtomicU64 = AtomicU64::new(0); // (fval << 32) | seq
static RCS_TO_RING: AtomicU64 = AtomicU64::new(0);  // (head << 32) | tail
static RCS_TO_STAT: AtomicU64 = AtomicU64::new(0);  // (ipehr << 32) | elst
static RCS_TO_CSB: AtomicU64 = AtomicU64::new(0);   // (hws_wr << 32) | csb_ptr
static RCS_TO_IIR: AtomicU64 = AtomicU64::new(0);   // (el_ctrl << 32) | ring_iir
static RCS_TO_CSB_HWS: AtomicU64 = AtomicU64::new(0);
static RCS_TO_CSB_MMIO: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn last_fail_code() -> u32 {
    LAST_RCS_FAIL.load(Ordering::Relaxed)
}

pub(crate) fn rcs_timeout_diag() -> Option<(u32, u32, u32, u32, u32, u32)> {
    let f = RCS_TO_FENCE.load(Ordering::Acquire);
    if f == 0 {
        return None;
    }
    let r = RCS_TO_RING.load(Ordering::Acquire);
    let s = RCS_TO_STAT.load(Ordering::Acquire);
    Some(((f >> 32) as u32, f as u32, (r >> 32) as u32, r as u32, s as u32, (s >> 32) as u32))
}

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub w: usize,
    pub h: usize,
    pub pitch: usize,
    pub offset: usize,
}
impl Layout {
    fn bytes(self, a8: bool) -> Option<usize> {
        let bpp = if a8 { 1 } else { 4 };
        if !(1..=4096).contains(&self.w)
            || !(1..=4096).contains(&self.h)
            || self.pitch < self.w * bpp
            || self.pitch > 1 << 18
            || self.pitch % 64 != 0
            || self.offset >= 16384
            || self.offset % 64 != 0
        {
            return None;
        }
        let n = self.offset + (self.h - 1) * self.pitch + self.w * bpp;
        (n <= WINDOW).then_some(n)
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Quad {
    pub rt: Layout,
    pub rt_fmt: SurfFmt,
    pub tex_fmt: SurfFmt,
    pub dst: [usize; 4], // half-open x0,y0,x1,y1
    pub scissor: [usize; 4],
    pub uv: [f32; 4],
    pub rgba: [f32; 4],
    pub blend: Blend,
    pub linear: bool,
}
impl Quad {
    fn scratch() -> Self {
        Self {
            rt: Layout {
                w: SIDE,
                h: SIDE,
                pitch: 256,
                offset: 0,
            },
            rt_fmt: SurfFmt::Bgra8,
            tex_fmt: SurfFmt::Bgra8,
            dst: [0, 0, SIDE, SIDE],
            scissor: [0, 0, SIDE, SIDE],
            uv: [0., 0., 1., 1.],
            rgba: [1.; 4],
            blend: Blend::Replace,
            linear: false,
        }
    }
    fn valid(self) -> bool {
        [self.dst, self.scissor]
            .into_iter()
            .all(|[x, y, r, b]| x < r && y < b && r <= self.rt.w && b <= self.rt.h)
            && self.rgba.into_iter().all(|v| (0.0..=1.0).contains(&v))
            && self.uv.into_iter().all(f32::is_finite)
    }
    // Bound ownership transfers to pages covered by the clipped draw.
    // A small glyph near the last scanline should not evict the whole desktop.
    fn touched_pages(self) -> core::ops::Range<usize> {
        let [x, y, r, b] = self.scissor;
        let first = self.rt.offset + y * self.rt.pitch + x * 4;
        let end = self.rt.offset + (b - 1) * self.rt.pitch + r * 4;
        first / 16384..end.div_ceil(16384)
    }
    fn vertices(self) -> [[f32; 12]; 6] {
        let [r, g, b, a] = self.rgba;
        [(0, 1), (2, 1), (0, 3), (0, 3), (2, 1), (2, 3)].map(|(x, y)| {
            [
                self.dst[x] as f32,
                self.dst[y] as f32,
                0.,
                1.,
                r,
                g,
                b,
                a,
                self.uv[x],
                self.uv[y],
                0.,
                1.,
            ]
        })
    }
    fn clip(self) -> [u32; 2] {
        let [x, y, r, b] = self.scissor;
        [xy(x, y), xy(r - 1, b - 1)]
    }
}
fn viewport(rt: Layout) -> [u32; 16] {
    [
        1.,
        1.,
        1.,
        0.,
        0.,
        0.,
        0.,
        0.,
        -1.,
        1.,
        -1.,
        1.,
        0.,
        (rt.w - 1) as f32,
        0.,
        (rt.h - 1) as f32,
    ]
    .map(f32::to_bits)
}
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
enum Program {
    Magenta = 0x1000,
    Texture = 0x2000,
    Color = 0x3000,
    Glyph = 0x4000,
    Constant = 0x5000,
    Raw = 0x6000,
    Fixed = 0x7000,
}
fn ps_blend(mode: Blend) -> u32 {
    let src = if mode == Blend::Straight { 3 } else { 1 };
    (1 << 30)
        | if mode == Blend::Replace {
            0
        } else {
            (1 << 29)
                | (1 << 24)
                | (0x13 << 19)
                | (src << 14)
                | (0x13 << 9)
                | ((mode == Blend::Straight) as u32) << 7
        }
}

static LOCK: AtomicBool = AtomicBool::new(false);
struct Rcs3dEngine {
    bar: u64,
    dma: u64,
    seq: u64,
    tail: u32,
    timed_out: bool,
    initialized: bool,
    rt_pt_used: usize,
    tex_pt_used: usize,
}
static mut RCS: Rcs3dEngine = Rcs3dEngine {
    bar: 0,
    dma: 0,
    seq: 1,
    tail: 0,
    timed_out: false,
    initialized: false,
    rt_pt_used: 0,
    tex_pt_used: 0,
};
pub(crate) fn ready() -> bool {
    RCS_3D_READY.load(Ordering::Acquire)
}
pub(crate) fn bgr10_ready() -> bool {
    RCS_BGR10_READY.load(Ordering::Acquire)
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Blend {
    Replace,
    Premultiplied,
    Straight,
}
fn blend_state(mode: Blend) -> [u32; 3] {
    let src = if mode == Blend::Straight { 3 } else { 1 };
    [
        ((mode == Blend::Straight) as u32) << 30,
        if mode == Blend::Replace {
            0
        } else {
            1 << 31 | src << 26 | 0x13 << 21 | 1 << 13 | 0x13 << 8
        },
        3,
    ]
}
fn surface(addr: u32, fmt: SurfFmt, layout: Layout) -> [u32; 16] {
    let mut s = [0; 16];
    let hw_fmt = match fmt {
        SurfFmt::Bgra8 => 0x0c0,   // ISL_FORMAT_B8G8R8A8_UNORM
        SurfFmt::Rgba8 => 0x0c7,   // ISL_FORMAT_R8G8B8A8_UNORM
        SurfFmt::Bgr10A2 => 0x0d1, // ISL_FORMAT_B10G10R10A2_UNORM (209)
        SurfFmt::A8 => 0x144,      // ISL_FORMAT_A8_UNORM
    };
    s[0] = (1 << 29) | (hw_fmt << 18) | (1 << 16) | (1 << 14);
    s[1] = 3 << 24;
    s[2] = xy(layout.w - 1, layout.h - 1);
    s[3] = layout.pitch as u32 - 1;
    // RGBA sample return order. The glyph shader reads response GRF 3.
    s[7] = (7 << 16)
        | if fmt == SurfFmt::A8 {
            0
        } else {
            (4 << 25) | (5 << 22) | (6 << 19)
        };
    s[8] = addr + layout.offset as u32;
    s
}
fn sampler(linear: bool) -> [u32; 4] {
    [
        if linear { (1 << 14) | (1 << 17) } else { 0 },
        0,
        0,
        2 | (2 << 3) | (2 << 6),
    ]
} // normalized, clamp to edge
struct Stream {
    words: [u32; 1024],
    len: usize,
}
impl Stream {
    fn put(&mut self, data: &[u32]) {
        self.words[self.len..self.len + data.len()].copy_from_slice(data);
        self.len += data.len()
    }
    fn packet(&mut self, header: u32, data: &[u32]) {
        self.put(&[header | ((data.len() - 1) as u32)]);
        self.put(data)
    }
    fn state(&mut self, sub: u32, data: &[u32]) {
        self.packet(0x78000000 | (sub << 16), data)
    }
    fn build(seq: u64, program: Program, q: Quad, draw: bool) -> Self {
        let texture = matches!(
            program,
            Program::Texture | Program::Glyph | Program::Raw | Program::Fixed
        );
        // VUE slots 2 and 3 are read together from offset one (32 bytes).
        // For varying shaders, r1/r2 are linear pixel barycentrics and
        // r3/r4 are the RGBA and UV coefficients for VUE slots 2 and 3.
        let attrs = matches!(
            program,
            Program::Texture | Program::Glyph | Program::Color | Program::Raw
        );
        let mut s = Self {
            words: [0; 1024],
            len: 0,
        };
        // Drain previous writes and flush Tile Cache before invalidating state, ISA, VF and the
        // PPGTT TLB (DW1 bit 18). Preserve the fixed probe command stream.
        s.packet(0x7a000000, &[(1 << 28) | (1 << 20) | (1 << 12), 0, 0, 0, 0]);
        s.packet(
            0x7a000000,
            &[
                (1 << 20)
                    | (((program != Program::Magenta) as u32) << 18)
                    | (1 << 11)
                    | (1 << 10)
                    | (1 << 4)
                    | (1 << 2),
                0,
                0,
                0,
                0,
            ],
        );
        s.put(&[0x69040300]); // PIPELINE_SELECT 3D
        let state = BASE | 1 | (3 << 4);
        let inst = va(ISA) | 1 | (3 << 4);
        // Xe2 SBA is 22 DW. Sizes occupy [31:12] in pages, bit 0 updates.
        let size = (16 << 12) | 1;
        s.packet(
            0x61010000,
            &[
                state,
                0,
                3 << 16,
                state,
                0,
                state,
                0,
                state,
                0,
                inst,
                0,
                size,
                size,
                size,
                size,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
        );
        s.packet(0x79190000, &[BASE | 3, 0, 4096]); // binding table pool
        // No push-constant payloads. Leave the first 16 KiB reserved.
        // One 64-byte VUE per vertex. ALLOC programs both slice fields.
        for stage in 0..4 {
            let start = if stage == 0 { 2 } else { 3 };
            let entries = if stage == 0 { 128 } else { 0 };
            s.state(
                0x58 + stage,
                &[(start << 10) | (start << 21), entries | (entries << 16)],
            );
        }
        s.state(0x0c, &[0]); // VF, no cut indices, no component packing
        s.state(0x4a, &[0]); // no generated vertex or instance IDs
        s.state(0x4b, &[4]); // TRILIST
        s.state(8, &[48 | (1 << 14) | (3 << 16), va(VB), 0, 6 * 48]);
        // Pretransformed VF -> VUE. Synthesize the zero header before XYZW,
        // RGBA and UV. No VS execution or dependence on a guessed handle ABI.
        s.state(
            9,
            &[
                1 << 25,
                0x22220000,
                1 << 25,
                0x11110000,
                (1 << 25) | 16,
                0x11110000,
                (1 << 25) | 32,
                0x11110000,
            ],
        );
        for i in 0..4 {
            s.state(0x49, &[i, 0])
        }
        s.state(0x10, &[0, 0, 0, 0, 0, 0, 0, (1 << 21) | (1 << 16)]);
        s.state(0x1b, &[0; 7]); // Xe2 HS is eight DW including header
        s.state(0x1c, &[0; 4]);
        s.state(0x1d, &[0; 10]);
        s.state(0x11, &[0; 9]); // HS TE DS GS
        s.state(0x12, &[0, if attrs { 1 << 8 } else { 0 }, 0]); // CLIP, screen coordinates
        s.state(0x13, &[0, 0, 0]); // SF
        s.state(0x0d, &[0]); // single sample at pixel center
        s.state(0x18, &[1]); // sample zero enabled
        s.state(0x50, &[(1 << 16) | (1 << 1), 0, 0, 0]); // RASTER, scissor
        s.state(
            0x1f,
            &[
                if attrs {
                    (3 << 28) | (2 << 22) | (1 << 11) | (1 << 5)
                } else {
                    0
                },
                0,
                0,
                if attrs { 0xf } else { 0 },
                0,
            ],
        ); // SBE
        s.state(0x14, &[if attrs { 1 << 14 } else { 0 }]); // WM
        s.state(0x2a, &[0x100]); // PS binding table
        s.state(0x2f, &[0x200]); // PS sampler
        s.state(
            0x20,
            &[
                // Gen20 DW1[0] enables K0, bit 1 clear selects SIMD16.
                (program as u32) | 1,
                0,
                if texture {
                    (1 << 27) | (2 << 18)
                } else {
                    1 << 18
                },
                0,
                0,
                31 << 23,
                if attrs { 3 << 16 } else { 1 << 16 },
                0,
                0,
                0,
                0,
            ],
        );
        s.state(0x4f, &[1 << 31]); // PS_EXTRA
        s.state(0x4d, &[ps_blend(q.blend)]); // PS_BLEND
        s.state(0x24, &[0x301]);
        s.state(0x23, &[0x400]);
        s.state(0x21, &[0x440]);
        s.state(0xf, &[0x500]); // scissor
        s.packet(0x79000000, &[0, xy(q.rt.w - 1, q.rt.h - 1), 0]);
        s.state(0x4e, &[0, 0, 0]); // WM_DEPTH_STENCIL
        if draw {
            s.packet(0x7b000000, &[4, 6, 0, 1, 0, 0]);
        }
        // PIPE_CONTROL: Tile Cache Flush, CS stall, RT flush, immediate qword to global GTT.
        s.packet(
            0x7a000000,
            &[
                (1 << 28) | (1 << 24) | (1 << 20) | (1 << 14) | (1 << 12),
                FENCE_VA,
                0,
                seq as u32,
                (seq >> 32) as u32,
            ],
        );
        if s.len & 1 != 0 {
            s.put(&[0])
        }
        s
    }
}
impl Rcs3dEngine {
    #[inline]
    fn scratch_pte(&self, is_rt: bool) -> u64 {
        if is_rt {
            (self.dma + DUMMY_SINK) | 3
        } else {
            (self.dma + DUMMY_ZERO) | 1
        }
    }
    fn setup(&self) {
        // Xe2 (Lunar Lake, vm_max_level = 4) hardware walks 5-level PPGTT:
        // PML5 (+0x0000) -> PML4 (+0x1000) -> PDPT (+0x2000) -> PD (+0x3000) -> PT (+0x4000)
        let root = self.dma + TABLE;
        unsafe {
            core::ptr::write_bytes((self.dma + DUMMY_ZERO) as *mut u8, 0, 8192);
            core::ptr::write_bytes(root as *mut u8, 0, 0x5000);
            for i in 0..4 {
                *((root + i * 4096) as *mut u64) = (root + (i + 1) * 4096) | 3
            }
            for (is_rt, addr, pt) in [(true, RCS_RT_VA, RT_PT), (false, RCS_TEX_VA, TEX_PT)] {
                let dummy = self.scratch_pte(is_rt);
                let slice = core::slice::from_raw_parts_mut((self.dma + pt) as *mut u64, WINDOW / 4096);
                slice.fill(dummy);
                for i in 0..16 {
                    *((root + 0x3000 + ((addr as u64 >> 21) + i) * 8) as *mut u64) =
                        (self.dma + pt + i * 4096) | 3;
                }
                clflush_range(self.dma + pt, PT_BYTES);
            }
            for (offset, count) in [(STATE, 16), (ISA, 16), (VB, 1), (RT, 4), (TEX, 4)] {
                for i in 0..count {
                    let pa = self.dma + offset + i * 4096;
                    *((root + 0x4000 + (va(offset) as u64 / 4096 + i) * 8) as *mut u64) = pa | 3;
                }
            }
            core::ptr::write_bytes((self.dma + RING) as *mut u8, 0, 8192);
            core::ptr::write_bytes((self.dma + STATE) as *mut u8, 0, 0x10000);
        }
        clflush_range(root, 0x5000);
        clflush_range(self.dma + RING, 8192);
        ggtt_map_range(self.bar, GGTT_RCS_HWS, self.dma + RCS_HWS_DMA, 4096);
        ggtt_map_range(self.bar, GGTT, self.dma + A, 0x82000);
    }
    fn shader(&self, off: u64, k: &KernelBlob) -> bool {
        if !k.valid_eot() || off > 0xf000 || off & 4095 != 0 {
            return false;
        }
        let p = self.dma + ISA + off;
        unsafe { core::ptr::copy_nonoverlapping(k.bytes.as_ptr(), p as *mut u8, k.len) }
        clflush_range(p, k.len);
        true
    }
    fn state(&self, q: Quad, tex: Layout, program: Program, guest: bool) {
        let heap = self.dma + STATE;
        let put = |off: u64, v: &[u32]| unsafe {
            core::ptr::copy_nonoverlapping(v.as_ptr(), (heap + off) as *mut u32, v.len())
        };
        put(0x100, &[0x600, 0x640]);
        put(0x200, &sampler(q.linear));
        put(0x300, &blend_state(q.blend));

        put(0x400, &[0, 1f32.to_bits()]);
        put(0x440, &viewport(q.rt));
        put(0x500, &q.clip());
        put(
            0x600,
            &surface(if guest { RCS_RT_VA } else { va(RT) }, q.rt_fmt, q.rt),
        );
        let tex_fmt = if program == Program::Glyph {
            SurfFmt::A8
        } else {
            q.tex_fmt
        };
        put(
            0x640,
            &surface(
                if guest { RCS_TEX_VA } else { va(TEX) },
                tex_fmt,
                tex,
            ),
        );
        clflush_range(heap, 4096);
        let vb = self.dma + VB;
        unsafe { (vb as *mut [[f32; 12]; 6]).write(q.vertices()) }
        clflush_range(vb, 6 * 48);
    }
    fn scrub_guest_windows(&mut self) {
        let max_ptes = WINDOW / 4096;
        for (is_rt, pt_off, used) in [
            (true, RT_PT, self.rt_pt_used),
            (false, TEX_PT, self.tex_pt_used),
        ] {
            let n = used.min(max_ptes);
            if n > 0 {
                let dummy = self.scratch_pte(is_rt);
                let pt = unsafe { core::slice::from_raw_parts_mut((self.dma + pt_off) as *mut u64, n) };
                pt.fill(dummy);
                clflush_range(self.dma + pt_off, n.max(4) * 8);
            }
        }
        self.rt_pt_used = 0;
        self.tex_pt_used = 0;
    }

    fn submit_words(&mut self, words: &[u32]) -> bool {
        if self.timed_out || words.is_empty() || words.len() > 1000 || words.len() % 2 != 0 {
            return false;
        }
        self.seq += 1;
        let ring = self.dma + RING;
        let mut start = self.tail as usize / 4;
        let mut head = self.tail;
        unsafe {
            if start + words.len() >= 1024 {
                start = 0;
                head = 0;
            }
            core::ptr::copy_nonoverlapping(
                words.as_ptr(),
                (ring as *mut u32).add(start),
                words.len(),
            );
        }
        let tail = ((start + words.len()) * 4) as u32;
        let slot = (self.seq & 1) * SLOT as u64;
        let lrc = self.dma + A + slot;
        unsafe { core::ptr::write_bytes(lrc as *mut u8, 0, SLOT) }
        write_context(
            lrc,
            self.dma + TABLE,
            REG_RCS0_BASE,
            RING_VA,
            head,
            tail,
        );
        clflush_range(lrc, SLOT);
        clflush_range(ring, 4096);
        let first_init = !self.initialized;
        self.initialized = true;
        launch_ctx(
            self.bar,
            REG_RCS0_BASE,
            GGTT + slot as u32,
            ((self.seq & 1) as u32) + 1,
            first_init,
        );
        for _ in 0..2_000_000 {
            clflush_range(self.dma + FENCE, 64);
            if unsafe { core::ptr::read_volatile((self.dma + FENCE) as *const u64) } == self.seq
                && mmio_r32(self.bar, REG_RCS0_BASE + RING_HEAD_OFF) & 0xffc == (tail & 0xffc)
            {
                super::drain_csb(self.bar, REG_RCS0_BASE, true);
                self.tail = tail % 4096;
                return true;
            }
            core::hint::spin_loop()
        }
        let fval = unsafe { core::ptr::read_volatile((self.dma + FENCE) as *const u64) } as u32;
        let head_now = mmio_r32(self.bar, REG_RCS0_BASE + RING_HEAD_OFF);
        let elst_now = mmio_r32(self.bar, REG_RCS0_BASE + RING_EXECLIST_STATUS_LO);
        let ipehr_now = mmio_r32(self.bar, REG_RCS0_BASE + 0x68);
        let csb_ptr_now = mmio_r32(self.bar, REG_RCS0_BASE + RING_CONTEXT_STATUS_PTR_OFF);
        let ring_iir_now = mmio_r32(self.bar, REG_RCS0_BASE + 0xA4);
        let el_ctrl_now = mmio_r32(self.bar, REG_RCS0_BASE + RING_EL_CTRL_OFF);
        clflush_range(self.dma + RCS_HWS_DMA + 0x40, 192);
        let hws_wr_now = unsafe { core::ptr::read_volatile((self.dma + RCS_HWS_DMA + 0xBC) as *const u32) };
        let wr_idx = (csb_ptr_now & 0xF).min(11) as u64;
        let csb_hws = unsafe { core::ptr::read_volatile((self.dma + RCS_HWS_DMA + 0x40 + wr_idx * 8) as *const u64) };
        let csb_mmio_lo = mmio_r32(self.bar, REG_RCS0_BASE + 0x370 + (wr_idx as u32) * 8);
        let csb_mmio_hi = mmio_r32(self.bar, REG_RCS0_BASE + 0x374 + (wr_idx as u32) * 8);
        RCS_TO_RING.store(((head_now as u64) << 32) | (tail as u64), Ordering::Release);
        RCS_TO_STAT.store(((ipehr_now as u64) << 32) | (elst_now as u64), Ordering::Release);
        RCS_TO_FENCE.store(((fval as u64) << 32) | ((self.seq as u32) as u64).max(1), Ordering::Release);
        RCS_TO_CSB.store(((hws_wr_now as u64) << 32) | (csb_ptr_now as u64), Ordering::Release);
        RCS_TO_IIR.store(((el_ctrl_now as u64) << 32) | (ring_iir_now as u64), Ordering::Release);
        RCS_TO_CSB_HWS.store(csb_hws, Ordering::Release);
        RCS_TO_CSB_MMIO.store(((csb_mmio_hi as u64) << 32) | (csb_mmio_lo as u64), Ordering::Release);
        self.timed_out = true;
        super::reset_engine(self.bar, 1 << 1);
        self.scrub_guest_windows();
        LAST_RCS_FAIL.store(0xA, Ordering::Relaxed);
        RCS_TEX_READY.store(false, Ordering::Release);
        RCS_BLEND_READY.store(false, Ordering::Release);
        RCS_A8_READY.store(false, Ordering::Release);
        RCS_BGR10_READY.store(false, Ordering::Release);
        RCS_3D_READY.store(false, Ordering::Release);
        false
    }
    fn probe_ppgtt(&mut self) -> (bool, u32) {
        let rt = (self.dma + RT) as *mut u32;
        unsafe { rt.write_volatile(0) };
        clflush_range(self.dma + RT, 64);
        let next_seq = self.seq + 1;
        let pkt = [
            (0x20 << 23) | 2, // MI_STORE_DATA_IMM (PPGTT)
            va(RT),
            0,
            0x3d3d130f,
            0x7a000004, // PIPE_CONTROL: CS stall + post-sync qword to GGTT FENCE_VA
            (1 << 24) | (1 << 20) | (1 << 14),
            FENCE_VA,
            0,
            next_seq as u32,
            (next_seq >> 32) as u32,
        ];
        let ok = self.submit_words(&pkt);
        clflush_range(self.dma + RT, 64);
        let val = unsafe { rt.read_volatile() };
        (ok && val == 0x3d3d130f, val)
    }
    fn submit(&mut self, q: Quad, tex: Layout, program: Program, guest: bool) -> bool {
        if self.timed_out {
            return false;
        }
        self.state(q, tex, program, guest);
        let cmd = Stream::build(self.seq + 1, program, q, true);
        self.submit_words(&cmd.words[..cmd.len])
    }

    // The lock owns both PT snapshots until the fence retires. Never translate
    // a mutable guest PTE a second time for the alias check or cache maintenance.
    fn map_guest_window(
        &mut self,
        is_rt: bool,
        byte_len: usize,
        flush: core::ops::Range<usize>,
        mut page_fn: impl FnMut(usize) -> Option<u64>,
    ) -> bool {
        if !(1..=WINDOW).contains(&byte_len) {
            return false;
        }
        let dummy = self.scratch_pte(is_rt);
        let pt_base = if is_rt { RT_PT } else { TEX_PT };
        let prev_used = if is_rt { &mut self.rt_pt_used } else { &mut self.tex_pt_used };
        let pt = unsafe {
            core::slice::from_raw_parts_mut((self.dma + pt_base) as *mut u64, WINDOW / 4096)
        };
        let pages_16k = byte_len.div_ceil(16384);
        let new_ptes = pages_16k * 4;
        for i in 0..pages_16k {
            let valid_pa = page_fn(i).filter(|&pa| {
                pa & 16383 == 0
                    && crate::valid_guest_range(pa, 16384)
                    && !(pa < self.dma + 0x400000 && pa + 16384 > self.dma)
            });
            let Some(pa) = valid_pa else {
                let clear_ptes = (i * 4).max(*prev_used);
                if clear_ptes > 0 {
                    pt[..clear_ptes].fill(dummy);
                    clflush_range(self.dma + pt_base, clear_ptes.max(4) * 8);
                    *prev_used = 0;
                }
                return false;
            };
            if flush.contains(&i) {
                clflush_range(pa, 16384);
            }
            install_page(pt, i, pa);
        }
        let old_ptes = *prev_used;
        if new_ptes < old_ptes {
            pt[new_ptes..old_ptes].fill(dummy);
        }
        let flush_ptes = new_ptes.max(old_ptes).max(4);
        *prev_used = new_ptes;
        clflush_range(self.dma + pt_base, flush_ptes * 8);
        true
    }

    fn guest(
        &mut self,
        q: Quad,
        program: Program,
        tex: Layout,
        dst: impl FnMut(usize) -> Option<u64>,
        src: impl FnMut(usize) -> Option<u64>,
    ) -> bool {
        let Some(n) = q.rt.bytes(false) else {
            LAST_RCS_FAIL.store(6, Ordering::Relaxed);
            return false;
        };
        if !q.valid() {
            LAST_RCS_FAIL.store(6, Ordering::Relaxed);
            return false;
        }
        if !self.map_guest_window(true, n, q.touched_pages(), dst) {
            LAST_RCS_FAIL.store(7, Ordering::Relaxed);
            return false;
        }
        let dma = self.dma;
        let snapshot = |pt, bytes: usize| unsafe {
            core::slice::from_raw_parts((dma + pt) as *const u64, bytes.div_ceil(16384) * 4)
        };
        let rt = snapshot(RT_PT, n);
        let keys =
            unsafe { core::slice::from_raw_parts_mut((dma + PFNS) as *mut u64, rt.len() / 4) };
        let src_pt = if program != Program::Color {
            let Some(m) = tex.bytes(program == Program::Glyph) else {
                self.scrub_guest_windows();
                LAST_RCS_FAIL.store(8, Ordering::Relaxed);
                return false;
            };
            if !self.map_guest_window(false, m, 0..m.div_ceil(16384), src) {
                self.scrub_guest_windows();
                LAST_RCS_FAIL.store(8, Ordering::Relaxed);
                return false;
            }
            snapshot(TEX_PT, m)
        } else {
            &[]
        };
        if !disjoint(rt, src_pt, keys) {
            self.scrub_guest_windows();
            LAST_RCS_FAIL.store(9, Ordering::Relaxed);
            return false;
        }
        if !self.submit(q, tex, program, true) {
            self.scrub_guest_windows();
            LAST_RCS_FAIL.store(0xA, Ordering::Relaxed);
            return false;
        }
        for i in q.touched_pages() {
            clflush_range(rt[i * 4] & !4095, 16384)
        }
        true
    }

    // Diagnostic draws never grant a capability. Use the same window and
    // background as the failed test and change just one shader stage at a time.
    fn diagnostic(&mut self, program: Program) -> Option<u32> {
        if self.timed_out {
            return None;
        }
        let mut q = Quad::scratch();
        let mut tex = q.rt;
        q.rgba = [0.5, 0.25, 0.125, 0.5];
        let sampling = matches!(program, Program::Raw | Program::Fixed);
        if sampling {
            tex.w = 61;
            tex.h = 59;
            q.dst = [0, 0, 61, 59];
            q.scissor = [1, 2, 60, 58];
            let kernel = xe2_airc::diagnostic_sample_ps(program == Program::Fixed).ok()?;
            if !self.shader(program as u64, &kernel) {
                return None;
            }
        } else if program == Program::Constant {
            q.blend = Blend::Premultiplied;
            let kernel = xe2_airc::builtin_solid_ps(q.rgba).ok()?;
            if !self.shader(program as u64, &kernel) {
                return None;
            }
        } else if program != Program::Color {
            return None;
        }
        self.seed_test(false);
        if !self.submit(q, tex, program, true) {
            return None;
        }
        let addr = self.dma + RT + if sampling { 4 * (2 * 64 + 1) } else { 0 };
        clflush_range(addr, 4);
        Some(unsafe { (addr as *const u32).read_volatile() })
    }
    fn seed_test(&self, glyph: bool) {
        let rt = (self.dma + RT) as *mut u32;
        let src = (self.dma + TEX) as *mut u32;
        for i in 0..PIXELS {
            let (x, y) = ((i % 64) as u32, (i / 64) as u32);
            unsafe {
                rt.add(i).write(0xff204060);
                src.add(i).write(if glyph {
                    0xff808000
                } else {
                    0xff008000 | (x * 4) << 16 | y * 4
                });
            }
        }
        clflush_range(rt as u64, PIXELS * 4);
        clflush_range(src as u64, PIXELS * 4);
    }

    // Exercise both dynamic VA windows using only owned scratch pages.
    fn test(&mut self, program: Program) -> (bool, u32) {
        if self.timed_out {
            return (false, 0);
        }
        let mut q = Quad::scratch();
        let mut tex = q.rt;
        let bg = 0xff204060u32;
        let rt = (self.dma + RT) as *mut u32;
        let dynamic = program != Program::Magenta;
        if dynamic {
            for (pt, off) in [(RT_PT, RT), (TEX_PT, TEX)] {
                let table =
                    unsafe { core::slice::from_raw_parts_mut((self.dma + pt) as *mut u64, 4) };
                install_page(table, 0, self.dma + off);
                clflush_range(self.dma + pt, 64);
            }
        }
        match program {
            Program::Magenta => {}
            Program::Constant | Program::Raw | Program::Fixed => return (false, 0),
            Program::Texture => {
                tex.w = 61;
                tex.h = 59;
                q.dst = [0, 0, 61, 59];
                q.scissor = [1, 2, 60, 58];
                q.rgba = [0.5, 0.25, 1., 1.];
            }
            Program::Color | Program::Glyph => {
                q.blend = Blend::Premultiplied;
                q.rgba = [0.5, 0.25, 0.125, 0.5];
                if program == Program::Glyph {
                    tex.pitch = 64
                }
            }
        }
        self.seed_test(program == Program::Glyph);
        if !self.submit(q, tex, program, dynamic) {
            return (false, 0);
        }
        clflush_range(rt as u64, PIXELS * 4);
        for i in 0..PIXELS {
            let (x, y) = (i % 64, i / 64);
            let want = match program {
                Program::Magenta => 0xffff00ff,
                Program::Constant | Program::Raw | Program::Fixed => return (false, 0),
                Program::Texture if (1..60).contains(&x) && (2..58).contains(&y) => {
                    0xff002000 | (x as u32 * 2) << 16 | y as u32 * 4
                }
                Program::Texture => bg,
                Program::Color => 0xff906050,
                Program::Glyph => match x % 4 {
                    0 => bg,
                    3 => 0xff906050,
                    _ => 0xff585058,
                },
            };
            let got = unsafe { rt.add(i).read_volatile() };
            let tolerance = if q.blend == Blend::Replace { 0 } else { 1 };
            if !got
                .to_le_bytes()
                .into_iter()
                .zip(u32::to_le_bytes(want))
                .all(|(a, b)| a.abs_diff(b) <= tolerance)
            {
                return (false, got);
            }
        }
        (true, 0)
    }

    /// Independent 10-bit B10G10R10A2_UNORM ('b3a8') readback gate for WindowServer RTs.
    fn test_bgr10(&mut self) -> (bool, u32) {
        if self.timed_out {
            return (false, 0);
        }
        let rt = (self.dma + RT) as *mut u32;
        // Map RT scratch into dynamic RT_PT
        let table = unsafe { core::slice::from_raw_parts_mut((self.dma + RT_PT) as *mut u64, 4) };
        install_page(table, 0, self.dma + RT);
        clflush_range(self.dma + RT_PT, 64);
        self.rt_pt_used = self.rt_pt_used.max(4);
        // Background: R=128/1023 (0.125), G=256/1023 (0.25), B=384/1023 (0.375), A=3 (1.0)
        let bg = (3u32 << 30) | (128u32 << 20) | (256u32 << 10) | 384u32;
        for i in 0..PIXELS {
            unsafe { rt.add(i).write(bg) };
        }
        clflush_range(rt as u64, PIXELS * 4);
        let mut q = Quad::scratch();
        q.rt_fmt = SurfFmt::Bgr10A2;
        q.blend = Blend::Premultiplied;
        q.rgba = [0.5, 0.25, 0.125, 0.5];
        if !self.submit(q, q.rt, Program::Color, true) {
            return (false, 0);
        }
        clflush_range(rt as u64, PIXELS * 4);
        // Premultiplied SrcOver: R=0.5625 (575), G=0.375 (384), B=0.3125 (320), A=1.0 (3)
        for i in 0..PIXELS {
            let got = unsafe { rt.add(i).read_volatile() };
            let got_b = got & 0x3ff;
            let got_g = (got >> 10) & 0x3ff;
            let got_r = (got >> 20) & 0x3ff;
            let got_a = (got >> 30) & 0x3;
            if got_r.abs_diff(575) > 4
                || got_g.abs_diff(384) > 4
                || got_b.abs_diff(320) > 4
                || got_a != 3
            {
                return (false, got);
            }
        }
        (true, 0)
    }
}
fn install_page(pt: &mut [u64], i: usize, pa: u64) {
    for j in 0..4 {
        pt[i * 4 + j] = (pa + j as u64 * 4096) | 3
    }
}
fn disjoint(rt: &[u64], src: &[u64], keys: &mut [u64]) -> bool {
    for (key, pte) in keys.iter_mut().zip(rt.iter().step_by(4)) {
        *key = *pte
    }
    keys.sort_unstable();
    !keys.windows(2).any(|p| p[0] == p[1])
        && src
            .iter()
            .step_by(4)
            .all(|p| keys.binary_search(p).is_err())
}
pub(super) fn init(bar: u64, dma: u64, ps: &KernelBlob, fast: bool) -> bool {
    let e = unsafe { &mut *core::ptr::addr_of_mut!(RCS) };
    e.bar = bar;
    e.dma = dma;
    e.setup();
    let Ok(vs) = builtin_passthrough_vs() else {
        return false;
    };
    let (ppgtt_ok, ppgtt_val) = e.probe_ppgtt();
    super::RCS_OUT.store(if ppgtt_ok { 0x3d00130f } else { ppgtt_val as u64 }, Ordering::Release);
    let state_ok = ppgtt_ok && e.shader(0, &vs) && e.shader(4096, ps) && {
        e.state(Quad::scratch(), Quad::scratch().rt, Program::Magenta, false);
        let state = Stream::build(e.seq + 1, Program::Magenta, Quad::scratch(), false);
        e.submit_words(&state.words[..state.len])
    };
    // Never use a timed-out ring again. A state-only failure must leave the
    // probe sentinel untouched and must not be followed by a draw.
    let solid = state_ok && e.test(Program::Magenta).0;
    {
        clflush_range(dma + FENCE, 64);
        clflush_range(dma + RT, 64);
        let fval = unsafe { core::ptr::read_volatile((dma + FENCE) as *const u64) };
        let rt0 = unsafe { core::ptr::read_volatile((dma + RT) as *const u32) };
        let _ = writeln!(
            SerialPort,
            "[intel-xe] RCS0 3D ppgtt=({},{:#x}) state_ok={} solid={} f={}/{} rt0={:#x} H={:#x} T={:#x} IPEHR={:#x} ELST={:#x}",
            ppgtt_ok,
            ppgtt_val,
            state_ok,
            solid,
            fval,
            e.seq,
            rt0,
            mmio_r32(bar, REG_RCS0_BASE + RING_HEAD_OFF),
            mmio_r32(bar, REG_RCS0_BASE + RING_TAIL_OFF),
            mmio_r32(bar, REG_RCS0_BASE + 0x68),
            mmio_r32(bar, REG_RCS0_BASE + RING_EXECLIST_STATUS_LO)
        );
    }
    let mut probe = |program: Program, build: fn() -> Result<KernelBlob, xe2_airc::Error>| {
        if !solid || e.timed_out || !build().is_ok_and(|k| e.shader(program as u64, &k)) {
            return (false, 0);
        }
        e.test(program)
    };
    let (tex, t) = probe(Program::Texture, builtin_textured_tinted_ps);
    let (blend, b) = probe(Program::Color, builtin_solid_color_ps);
    let (a8, a) = probe(Program::Glyph, builtin_a8_glyph_ps);
    let (bgr10, b10) = if blend && !e.timed_out {
        e.test_bgr10()
    } else {
        (false, 0)
    };
    if solid && !e.timed_out && (!blend || !tex || !a8) {
        let input = e.diagnostic(Program::Color);
        let constant = e.diagnostic(Program::Constant);
        let raw = e.diagnostic(Program::Raw);
        let fixed = e.diagnostic(Program::Fixed);
        let _ = writeln!(
            SerialPort,
            "[intel-xe] RCS0 isolate input00={:x?} const_over00={:x?} raw12={:x?} fixed12={:x?}",
            input, constant, raw, fixed
        );
    }
    // Replace boot-probe scratch mappings with safe dummy PPGTT PTEs so sampler/RT prefetch never hits Not-Present (0).
    for (is_rt, pt_off) in [(true, RT_PT), (false, TEX_PT)] {
        let pt = unsafe { core::slice::from_raw_parts_mut((dma + pt_off) as *mut u64, 4) };
        pt.fill(e.scratch_pte(is_rt));
        clflush_range(dma + pt_off, 64);
    }
    e.rt_pt_used = 0;
    e.tex_pt_used = 0;
    if fast && solid && !e.timed_out {
        let mut pass = 0u32;
        for _ in 0..12 {
            if !e.test(Program::Magenta).0 {
                break;
            }
            pass += 1;
        }
        let csb = RCS_TO_CSB.load(Ordering::Acquire);
        let stat = RCS_TO_STAT.load(Ordering::Acquire);
        let _ = writeln!(
            SerialPort,
            "[intel-xe] RCS0 rcs12=(ok={}, pass={}/12, seq={}, pre_ptr={:#x}, hws_wr={:#x}, pre_elst={:#x}, hws={:#x}, mmio={:#x})",
            pass == 12,
            pass,
            e.seq,
            csb as u32,
            (csb >> 32) as u32,
            stat as u32,
            RCS_TO_CSB_HWS.load(Ordering::Acquire),
            RCS_TO_CSB_MMIO.load(Ordering::Acquire)
        );
    }
    let live = solid && !e.timed_out;
    RCS_TEX_READY.store(tex && live, Ordering::Release);
    RCS_BLEND_READY.store(blend && live, Ordering::Release);
    RCS_A8_READY.store(a8 && live, Ordering::Release);
    RCS_BGR10_READY.store(bgr10 && live, Ordering::Release);
    RCS_3D_READY.store(live, Ordering::Release);
    let _ = writeln!(
        SerialPort,
        "[intel-xe] RCS0 3D caps: solid={} tex={} blend={} a8={} bgr10={} fail_px=({:#x},{:#x},{:#x},{:#x}) timeout={}",
        solid, tex, blend, a8, bgr10, t, b, a, b10, e.timed_out
    );
    live
}

fn dispatch(
    q: Quad,
    program: Program,
    tex: Layout,
    dst: impl FnMut(usize) -> Option<u64>,
    src: impl FnMut(usize) -> Option<u64>,
) -> bool {
    let bgr10_needed = q.rt_fmt == SurfFmt::Bgr10A2 || q.tex_fmt == SurfFmt::Bgr10A2;
    let cap = (!bgr10_needed || RCS_BGR10_READY.load(Ordering::Acquire))
        && match program {
            Program::Color => RCS_BLEND_READY.load(Ordering::Acquire),
            Program::Texture => {
                RCS_TEX_READY.load(Ordering::Acquire)
                    && (q.blend == Blend::Replace || RCS_BLEND_READY.load(Ordering::Acquire))
            }
            Program::Glyph => {
                RCS_A8_READY.load(Ordering::Acquire) && q.blend == Blend::Premultiplied
            }
            Program::Magenta | Program::Constant | Program::Raw | Program::Fixed => false,
        };
    if !ready() {
        LAST_RCS_FAIL.store(4, Ordering::Relaxed);
        return false;
    }
    if !cap || LOCK.swap(true, Ordering::Acquire) {
        LAST_RCS_FAIL.store(5, Ordering::Relaxed);
        return false;
    }
    let e = unsafe { &mut *core::ptr::addr_of_mut!(RCS) };
    let ok = ready() && e.guest(q, program, tex, dst, src);
    LOCK.store(false, Ordering::Release);
    ok
}
pub(crate) fn draw_solid_phys(q: Quad, dst: impl FnMut(usize) -> Option<u64>) -> bool {
    dispatch(q, Program::Color, Quad::scratch().rt, dst, |_| None)
}
pub(crate) fn draw_textured_phys(
    q: Quad,
    tex: Layout,
    dst: impl FnMut(usize) -> Option<u64>,
    src: impl FnMut(usize) -> Option<u64>,
) -> bool {
    dispatch(q, Program::Texture, tex, dst, src)
}
pub(crate) fn draw_a8_glyph_phys(
    q: Quad,
    tex: Layout,
    dst: impl FnMut(usize) -> Option<u64>,
    src: impl FnMut(usize) -> Option<u64>,
) -> bool {
    dispatch(q, Program::Glyph, tex, dst, src)
}
pub(super) fn badge(dst: u64) -> bool {
    if !ready() || LOCK.swap(true, Ordering::Acquire) {
        return false;
    }
    let e = unsafe { &mut *core::ptr::addr_of_mut!(RCS) };
    let ok = ready() && e.test(Program::Magenta).0;
    if ok {
        unsafe { core::ptr::copy_nonoverlapping((e.dma + RT) as *const u8, dst as *mut u8, 16384) }
        clflush_range(dst, 16384);
    }
    LOCK.store(false, Ordering::Release);
    ok
}
#[cfg(test)]
mod tests {
    use super::*;
    fn validate(r: &[(u64, u64)], min: u64, max: u64) {
        let mut last = min;
        for &(base, len) in r {
            assert!(base >= last && len > 0 && base % 4096 == 0 && len % 4096 == 0);
            last = base.checked_add(len).unwrap();
            assert!(last <= max)
        }
    }
    #[test]
    fn dma_windows() {
        validate(
            &[
                (0, 4096),
                (0x10000, 65536),
                (0x20000, 65536),
                (0x40000, 16384),
                (0x50000, 4096),
                (0x100000, 65536),
                (0x110000, 4096),
                (0x120000, 4096),
                (BCS_HWS_DMA, 4096),
                (RCS_HWS_DMA, 4096),
                (SCRATCH, 32768),
                (0x150000, 32768),
                (0x180000, 0x40000),
                (0x1c0000, 4096),
                (ROOT, 0x87000),
                (TABLE, 20480),
                (RT_PT, PT_BYTES as u64),
                (TEX_PT, PT_BYTES as u64),
                (PFNS, 0x4000),
                (A, SLOT as u64),
                (A + SLOT as u64, SLOT as u64),
                (RING, 4096),
                (FENCE, 4096),
                (STATE, 65536),
                (ISA, 65536),
                (VB, 4096),
                (RT, 16384),
                (TEX, 16384),
                (DUMMY_ZERO, 4096),
                (DUMMY_SINK, 4096),
            ],
            0,
            0x400000,
        );
        assert_eq!(RING - A, (RING_VA - GGTT) as u64);
        assert_eq!(FENCE - A, (FENCE_VA - GGTT) as u64);
    }
    #[test]
    fn ggtt_windows() {
        validate(
            &[
                (GGTT_FW_BASE as u64, 1 << 20),
                (GGTT_RSA_BASE as u64, 4096),
                (GGTT_LOG_BASE as u64, 65536),
                (GGTT_ADS_BASE as u64, 65536),
                (GGTT_H2G_DESC as u64, 4096),
                (GGTT_H2G_BUFF as u64, 4096),
                (GGTT_G2H_DESC as u64, 4096),
                (GGTT_G2H_BUFF as u64, 4096),
                (GGTT_HWCFG_BUF as u64, 4096),
                (GGTT_BCS_LRC as u64, 65536),
                (GGTT_BCS_RING as u64, 4096),
                (GGTT_TEST_OUT as u64, 4096),
                (GGTT_BCS_HWS as u64, 4096),
                (GGTT_RCS_HWS as u64, 4096),
                (RCS_LRC as u64, 0x40000),
                (RCS_RING as u64, 4096),
                (GGTT as u64, 0x82000),
            ],
            0x10000000,
            1 << 32,
        )
    }
    #[test]
    fn ppgtt_windows() {
        validate(
            &[
                (va(STATE) as u64, 65536),
                (va(ISA) as u64, 65536),
                (va(VB) as u64, 4096),
                (va(RT) as u64, 16384),
                (va(TEX) as u64, 16384),
                (RCS_RT_VA as u64, WINDOW as u64),
                (RCS_TEX_VA as u64, WINDOW as u64),
            ],
            4096,
            1 << 30,
        )
    }
    #[test]
    fn stream_lengths_and_fence() {
        for program in [
            Program::Color,
            Program::Texture,
            Program::Glyph,
            Program::Magenta,
        ] {
            let s = Stream::build(0x123456789, program, Quad::scratch(), true);
            assert_eq!(s.len % 2, 0);
            assert!(s.len < 512);
            let mut i = 0;
            let mut draw = false;
            let mut fence = false;
            while i < s.len {
                let header = s.words[i];
                if header == 0 || header == 0x69040300 {
                    i += 1;
                    continue;
                }
                let n = 2 + (header & 255) as usize;
                assert!(i + n <= s.len);
                if header == 0x7b000005 {
                    draw = true;
                    assert_eq!(s.words[i + 2], 6)
                }
                if header == 0x7a000004 && draw {
                    assert_eq!(&s.words[i + 2..i + 6], &[FENCE_VA, 0, 0x23456789, 1]);
                    fence = true
                }
                i += n
            }
            assert!(draw && fence)
        }
    }
    #[test]
    fn gen20_state_and_dispatch() {
        let state = Stream::build(3, Program::Magenta, Quad::scratch(), false);
        let draw = Stream::build(4, Program::Magenta, Quad::scratch(), true);
        assert_eq!((state.len, draw.len), (194, 200));
        let words = &state.words[..state.len];
        assert!(!words.contains(&0x7b000005));
        let primitive = draw.words.iter().position(|&v| v == 0x7b000005).unwrap();
        assert_eq!(&words[..primitive], &draw.words[..primitive]);
        assert_eq!(words[primitive], 0x7a000004);
        assert_eq!(words[primitive + 4], 3);
        let packet = |header| {
            let i = words.iter().position(|&v| v == header).unwrap();
            &words[i..i + 2 + (header & 255) as usize]
        };
        assert_eq!(packet(0x61010014)[10], va(ISA) | 0x31);
        assert_eq!(&packet(0x61010014)[12..16], &[0x10001; 4]);
        assert_eq!(packet(0x781b0006).len(), 8);
        assert_eq!(packet(0x78100007)[7] & 1, 0);
        assert_eq!(packet(0x78090007)[2], 0x22220000);
        assert_eq!(packet(0x7820000a)[1], 0x1001);
        assert_eq!(packet(0x7820000a)[6] & 7, 0);
        assert_eq!(packet(0x78500003)[1], 0x10002);
        assert_eq!(packet(0x78180000)[1], 1);
        assert_eq!(packet(0x78580001)[2], 0x00800080);
        let rt = surface(va(RT), SurfFmt::Bgra8, Quad::scratch().rt);
        assert_eq!(rt[0] >> 29, 1);
        assert_eq!(rt[0] >> 12 & 3, 0);
        assert_eq!(rt[6], 0);
        assert_eq!(rt[8], va(RT));
        assert_eq!(rt[12], 0);
    }
    #[test]
    fn formats_and_blend() {
        assert_eq!(surface(va(RT), SurfFmt::Bgra8, Quad::scratch().rt)[3], 255);
        assert_eq!(
            surface(va(RT), SurfFmt::Bgr10A2, Quad::scratch().rt)[0] >> 18 & 511,
            0xd1
        );
        assert_eq!(
            surface(
                va(TEX),
                SurfFmt::A8,
                Layout {
                    pitch: 64,
                    ..Quad::scratch().rt
                }
            )[3],
            63
        );
        assert_ne!(
            blend_state(Blend::Premultiplied),
            blend_state(Blend::Straight)
        );
        assert_eq!(blend_state(Blend::Replace)[1], 0);
    }
    #[test]
    fn dynamic_surface_and_vertices() {
        let rt = Layout {
            w: 1920,
            h: 1200,
            pitch: 7680,
            offset: 128,
        };
        assert_eq!(rt.bytes(false), Some(9_216_128));
        let s = surface(RCS_RT_VA, SurfFmt::Bgra8, rt);
        assert_eq!(s[2], xy(1919, 1199));
        assert_eq!(s[3], 7679);
        assert_eq!(s[8], RCS_RT_VA + 128);
        assert_eq!(s[7], 0x09770000);
        assert_eq!(s[0] >> 18 & 511, 0xc0);
        let mask = Layout {
            w: 61,
            h: 59,
            pitch: 64,
            offset: 0,
        };
        let a = surface(RCS_TEX_VA, SurfFmt::A8, mask);
        assert_eq!(a[0] >> 18 & 511, 0x144);
        assert_eq!(a[2], xy(60, 58));
        assert_eq!(a[3], 63);
        assert_eq!(a[7], 7 << 16);
        assert_eq!(viewport(rt)[13], 1919f32.to_bits());
        assert_eq!(viewport(rt)[15], 1199f32.to_bits());
        let q = Quad {
            rt,
            rt_fmt: SurfFmt::Bgra8,
            tex_fmt: SurfFmt::Bgra8,
            dst: [30, 40, 1870, 1150],
            scissor: [80, 90, 1700, 1100],
            rgba: [0.25, 0.5, 0., 0.75],
            uv: [0.1, 0.2, 0.8, 0.9],
            linear: true,
            blend: Blend::Premultiplied,
        };
        assert!(q.valid());
        assert_eq!(q.touched_pages(), 42..516);
        assert_eq!(q.clip(), [xy(80, 90), xy(1699, 1099)]);
        let v = q.vertices();
        assert_eq!(
            v[0],
            [30., 40., 0., 1., 0.25, 0.5, 0., 0.75, 0.1, 0.2, 0., 1.]
        );
        assert_eq!(&v[5][..2], &[1870., 1150.]);
        assert_eq!(&v[5][8..10], &[0.8, 0.9]);
        assert_eq!(v[2], v[3]);
        assert_eq!(v[1], v[4]);
        let stream = Stream::build(11, Program::Texture, q, true);
        assert!(
            stream.words[..stream.len]
                .windows(4)
                .any(|w| w == [0x79000002, 0, xy(1919, 1199), 0])
        );
        assert_ne!(stream.words[7] & (1 << 18), 0);
        assert_eq!(sampler(true)[0], 0x24000);
        assert!(
            !Quad {
                scissor: [0, 0, 1921, 1],
                ..q
            }
            .valid()
        );
        assert!(
            !Quad {
                uv: [f32::NAN; 4],
                ..q
            }
            .valid()
        );
        for invalid in [
            Layout { w: 0, ..rt },
            Layout { pitch: 7676, ..rt },
            Layout { pitch: 7681, ..rt },
            Layout { h: 4097, ..rt },
            Layout { offset: 2, ..rt },
            Layout {
                offset: 16384,
                ..rt
            },
        ] {
            assert_eq!(invalid.bytes(false), None);
        }
        let full = Layout {
            w: 4096,
            h: 2048,
            pitch: 16384,
            offset: 0,
        };
        assert_eq!(full.bytes(false), Some(WINDOW));
        assert_eq!(Layout { offset: 4, ..full }.bytes(false), None);
    }
    #[test]
    fn pfn_snapshot_rejects_aliases() {
        let mut dst = [0; 8];
        let mut src = [0; 8];
        let mut keys = [0; 2];
        install_page(&mut dst, 0, 0x8000);
        install_page(&mut dst, 1, 0x4000);
        assert_eq!(
            dst,
            [
                0x8003, 0x9003, 0xa003, 0xb003, 0x4003, 0x5003, 0x6003, 0x7003
            ]
        );
        install_page(&mut src, 0, 0x10000);
        install_page(&mut src, 1, 0x14000);
        assert!(disjoint(&dst, &src, &mut keys));
        install_page(&mut src, 1, 0x8000);
        assert!(!disjoint(&dst, &src, &mut keys));
        install_page(&mut dst, 1, 0x8000);
        assert!(!disjoint(&dst, &[], &mut keys));
        assert_eq!(WINDOW / 16384 * 8, 0x4000);
        assert_eq!(PT_BYTES, 0x10000);
    }
    #[test]
    fn blend_packets_agree() {
        for (mode, src) in [(Blend::Premultiplied, 1), (Blend::Straight, 3)] {
            let [header, rt, clamp] = blend_state(mode);
            let ps = ps_blend(mode);
            assert_eq!(header >> 30, (ps >> 7) & 1);
            assert_eq!(rt >> 31, 1);
            assert_eq!(rt & 15, 0);
            assert_eq!(clamp, 3);
            assert_eq!(ps >> 29, 3);
            for (a, b, value) in [(26, 14, src), (21, 9, 0x13), (13, 24, 1), (8, 19, 0x13)] {
                assert_eq!((rt >> a) & 31, value);
                assert_eq!((ps >> b) & 31, value);
            }
        }
    }
    #[test]
    fn setup_and_sampler_packets() {
        for program in [
            Program::Color,
            Program::Texture,
            Program::Glyph,
            Program::Constant,
            Program::Raw,
            Program::Fixed,
        ] {
            let s = Stream::build(7, program, Quad::scratch(), true);
            let dw = |header, offset: usize| {
                s.words[s.words[..s.len].iter().position(|&v| v == header).unwrap() + offset]
            };
            let attrs = !matches!(program, Program::Fixed | Program::Constant);
            let sample = !matches!(program, Program::Color | Program::Constant);
            assert_eq!(dw(0x781f0004, 1), if attrs { 0x30800820 } else { 0 });
            assert_eq!(dw(0x781f0004, 3), 0);
            assert_eq!(dw(0x781f0004, 4), if attrs { 15 } else { 0 });
            assert_eq!(dw(0x78140000, 1), if attrs { 1 << 14 } else { 0 });
            assert_eq!(dw(0x7820000a, 7), if attrs { 3 << 16 } else { 1 << 16 });
            assert_eq!(dw(0x7820000a, 3), if sample { 0x08080000 } else { 1 << 18 });
            assert_eq!(dw(0x782a0000, 1), 0x100);
            assert_eq!(dw(0x782f0000, 1), 0x200);
            assert_eq!(dw(0x784f0000, 1), 1 << 31);
        }
        assert_eq!(sampler(false), [0, 0, 0, 0x92]);
    }
    #[test]
    fn unique_contexts() {
        for i in 1..4096 {
            assert_ne!(context_id(i), context_id(i + 1));
            assert_ne!(context_id(i), context_id(i + 2));
            assert_ne!(context_id(i), 0)
        }
    }
}
