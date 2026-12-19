//! Software 2D Metal compositor for `AppleParavirtGPU` `VCh 1 op=0x43` (`APVCmdExecIndirect3`).
//!
//! Decodes `AppleParavirtGPUMetalIOGPUFamily` serialized `MTLBlitCommandEncoder` (type 2) and
//! `MTLRenderCommandEncoder` (type 0) streams directly from guest GPU VA space, executes texture
//! uploads and 2D quad draws into `IOSurface` / `Texture` render targets, and feeds real macOS
//! WindowServer frames to `VCh 4 op=0x8` (`SWAP`) -> UEFI GOP framebuffer.

use crate::serial::SerialPort;
use core::fmt::Write;

#[inline]
fn valid_guest_phys(phys: u64) -> bool {
    crate::valid_guest_phys(phys)
}

#[inline]
fn valid_guest_range(phys: u64, len: u64) -> bool {
    crate::valid_guest_range(phys, len)
}

#[inline]
pub unsafe fn translate_gpu_va(root_phys: u64, depth: u32, gpu_va: u64) -> Option<u64> {
    if !valid_guest_phys(root_phys) || depth == 0 || depth > 4 {
        return None;
    }
    let pfn = gpu_va >> 14;
    let mut table = root_phys;
    let mut shift = (depth - 1) * 12;
    for lvl in 0..depth {
        let idx = ((pfn >> shift) & 0xfff) as usize;
        if !valid_guest_range(table, 16384) {
            return None;
        }
        let entry = unsafe { core::ptr::read_volatile((table as *const u32).add(idx)) };
        let child_pfn = (entry & 0x7FFF_FFFF) as u64;
        if child_pfn == 0 {
            return None;
        }
        let next_phys = child_pfn << 14;
        if lvl + 1 == depth {
            return if valid_guest_phys(next_phys) {
                Some(next_phys + (gpu_va & 0x3fff))
            } else {
                None
            };
        }
        table = next_phys;
        shift -= 12;
    }
    None
}

#[inline]
unsafe fn read_gpu_u32(root: u64, depth: u32, gva: u64) -> u32 {
    if let Some(pa) = unsafe { translate_gpu_va(root, depth, gva) } {
        if valid_guest_range(pa, 4) {
            return unsafe { core::ptr::read_volatile(pa as *const u32) };
        }
    }
    0
}

#[inline]
unsafe fn read_gpu_u8(root: u64, depth: u32, gva: u64) -> u8 {
    let aligned = gva & !3;
    let w = unsafe { read_gpu_u32(root, depth, aligned) };
    ((w >> ((gva & 3) * 8)) & 0xff) as u8
}

#[inline]
unsafe fn read_gpu_u16_unaligned(root: u64, depth: u32, gva: u64) -> u16 {
    let b0 = unsafe { read_gpu_u8(root, depth, gva) } as u16;
    let b1 = unsafe { read_gpu_u8(root, depth, gva.wrapping_add(1)) } as u16;
    b0 | (b1 << 8)
}

#[inline]
#[allow(dead_code)]
unsafe fn read_gpu_u32_unaligned(root: u64, depth: u32, gva: u64) -> u32 {
    if (gva & 3) == 0 {
        return unsafe { read_gpu_u32(root, depth, gva) };
    }
    let b0 = unsafe { read_gpu_u8(root, depth, gva) } as u32;
    let b1 = unsafe { read_gpu_u8(root, depth, gva.wrapping_add(1)) } as u32;
    let b2 = unsafe { read_gpu_u8(root, depth, gva.wrapping_add(2)) } as u32;
    let b3 = unsafe { read_gpu_u8(root, depth, gva.wrapping_add(3)) } as u32;
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

#[inline]
unsafe fn read_gpu_u64(root: u64, depth: u32, gva: u64) -> u64 {
    let lo = unsafe { read_gpu_u32(root, depth, gva) } as u64;
    let hi = unsafe { read_gpu_u32(root, depth, gva.wrapping_add(4)) } as u64;
    lo | (hi << 32)
}

#[inline]
unsafe fn read_gpu_f32(root: u64, depth: u32, gva: u64) -> f32 {
    f32::from_bits(unsafe { read_gpu_u32(root, depth, gva) })
}

#[inline]
#[allow(dead_code)]
unsafe fn read_gpu_f64(root: u64, depth: u32, gva: u64) -> f64 {
    f64::from_bits(unsafe { read_gpu_u64(root, depth, gva) })
}

#[derive(Clone, Copy)]
enum Backing {
    None,
    /// Linear/paged GPU VA backing (`type = 2` Texture).
    GpuVa { gva: u64 },
    /// `IOSurface` 16 KiB page table (`type = 11` MapperRefTexture).
    IoSurface {
        pt_phys: u64,
        pt_is_2level: bool,
        base_offset: usize,
    },
}

#[derive(Clone, Copy)]
struct TexInfo {
    backing: Backing,
    width: usize,
    height: usize,
    bpr: usize,
    pixfmt: u32,
}

impl TexInfo {
    const EMPTY: Self = Self {
        backing: Backing::None,
        width: 0,
        height: 0,
        bpr: 0,
        pixfmt: 0,
    };

    #[inline]
    fn is_unknown(&self) -> bool {
        self.pixfmt == 0
    }

    #[inline]
    fn is_bgr10(&self) -> bool {
        self.pixfmt == 0x6233_6138 || self.pixfmt == 0x7733_3072 || self.pixfmt == 0x6c31_3072
    }

    #[inline]
    fn is_rgb10a2(&self) -> bool {
        self.pixfmt == RGB10A2
    }

    #[inline]
    fn is_rgba16f(&self) -> bool {
        self.pixfmt == RGBA16F
    }

    #[inline]
    fn is_bgra10_xr(&self) -> bool {
        self.pixfmt == BGRA10_XR || self.pixfmt == 0x7734_3061
    }

    #[inline]
    fn is_bgr10_xr(&self) -> bool {
        self.pixfmt == BGR10_XR
    }

    #[inline]
    fn is_rgba8(&self) -> bool {
        self.pixfmt == 0x5247_4241
    }

    #[inline]
    fn is_rg8(&self) -> bool {
        self.pixfmt == 0x5247_3820
    }

    #[inline]
    fn is_a8(&self) -> bool {
        matches!(self.pixfmt, 0x4138_2020 | 0x5238_2020)
    }

    #[inline]
    fn bpp(&self) -> usize {
        bpp_for_fourcc(self.pixfmt)
    }
}

#[inline]
pub(crate) fn bpp_for_fourcc(pixfmt: u32) -> usize {
    match pixfmt {
        0 => 0,
        0x4138_2020 | 0x5238_2020 => 1,
        0x5247_3820 => 2,
        RGBA16F | BGRA10_XR | 0x7734_3061 => 8,
        _ => 4,
    }
}

#[inline]
fn mtl_pf_to_fourcc(mtl_pf: u16) -> u32 {
    match mtl_pf {
        1 => 0x4138_2020,           // A8Unorm
        10 | 12 | 13 => 0x5238_2020, // R8 variants keep the byte-wide software path.
        30 | 32 | 33 => 0x5247_3820, // 'RG8 ' (RG8Unorm)
        70 | 71 => 0x5247_4241,      // 'RGBA' (RGBA8Unorm / sRGB)
        80 | 81 => BGRA,             // 'BGRA' (BGRA8Unorm / sRGB)
        90 => RGB10A2,               // RGB10A2Unorm
        94 => 0x6233_6138,           // 'b3a8' (BGR10A2Unorm)
        115 => RGBA16F,              // RGBA16Float (8 bpp)
        552 | 553 => BGRA10_XR,      // BGRA10_XR / _sRGB (8 bpp)
        554 | 555 => BGR10_XR,       // BGR10_XR / _sRGB (4 bpp)
        _ => 0, // Unknown layouts cannot be submitted to hardware.
    }
}

// APV has no separate library-create callback in the decoded protocol. Inspect
// first-bound pipeline buffers and inline library payloads. Never execute guest
// kernels until their complete pipeline ABI has been validated.
struct ShaderCache {
    entries: [Option<(u64, xe2_airc::KernelBlob)>; 4],
    buffer: [u8; 32768],
    attempts: u32,
}
static mut SHADERS: ShaderCache = ShaderCache {
    entries: [const { None }; 4],
    buffer: [0; 32768],
    attempts: 0,
};
static COMPILING: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
unsafe fn on_resource_create(root: u64, depth: u32, addr: u64, len: usize) {
    use core::sync::atomic::Ordering;
    if !(4..=32768).contains(&len) || addr.checked_add(len as u64).is_none() || addr & 3 != 0 {
        return;
    }
    let magic = unsafe { read_gpu_u32(root, depth, addr) };
    if !matches!(magic, 0x424c544d | 0xdec04342 | 0x0b17c0de)
        || COMPILING.swap(true, Ordering::Acquire)
    {
        return;
    }
    let cache = unsafe { &mut *core::ptr::addr_of_mut!(SHADERS) };
    let bytes = &mut cache.buffer[..len];
    let mut hash = 0xcbf29ce484222325u64;
    for (i, chunk) in bytes.chunks_mut(4).enumerate() {
        let w = unsafe { read_gpu_u32(root, depth, addr + 4 * i as u64) };
        chunk.copy_from_slice(&w.to_le_bytes()[..chunk.len()]);
        hash = (hash ^ w as u64).wrapping_mul(0x100000001b3);
    }
    let slot = &mut cache.entries[(hash & 3) as usize];
    if !slot.as_ref().is_some_and(|(key, _)| *key == hash) {
        let result = if magic == 0x424c544d {
            xe2_airc::compile_mtlb(bytes)
        } else {
            xe2_airc::compile_air_bitcode(bytes, xe2_airc::Stage::Fragment)
        };
        if cache.attempts < 4 {
            let _ = writeln!(
                SerialPort,
                "[metal-sw] AIR bytes={} Xe2={:?}",
                len,
                result.as_ref().map(|k| k.len)
            );
        }
        cache.attempts = cache.attempts.saturating_add(1);
        if let Ok(kernel) = result {
            *slot = Some((hash, kernel));
        }
    }
    COMPILING.store(false, Ordering::Release);
}

use crate::intel_xe::{
    self,
    xe2_3d::{self, Blend, Layout, Quad, SurfFmt},
};
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
const BGRA: u32 = 0x4247_5241;
const RGB10A2: u32 = 0x7231_3061;
const RGBA16F: u32 = 0x5247_6841;
const BGRA10_XR: u32 = 0x6267_7872;
const BGR10_XR: u32 = 0x6233_7872;

static GPU_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static GPU_LAST_REJECT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// Snapshot of `[bcs_fill, bcs_copy, rcs_solid, rcs_tex, rcs_a8, sw_fallback]` draw counters.
pub fn gpu_stats() -> [u64; 6] {
    GPU_COUNTS.each_ref().map(|n| n.load(Relaxed))
}

/// Last hardware-acceleration rejection code (`0`=none, `1`=rt_fmt, `2`=src_fmt, `3`=small,
/// `4..A`=RCS gate/map/disjoint/timeout, `C`=tri_fallback).
pub fn last_reject_code() -> u32 {
    let r = xe2_3d::last_fail_code();
    if r != 0 { r } else { GPU_LAST_REJECT.load(Relaxed) }
}

#[derive(Clone, Copy, PartialEq)]
enum Path {
    Fill,
    Copy,
    Solid,
    Texture,
    Glyph,
    Software,
}
fn record(path: Path) {
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    let first = GPU_COUNTS[path as usize].fetch_add(1, Relaxed) == 0;
    let total = TOTAL.fetch_add(1, Relaxed) + 1;
    if (first && path != Path::Software) || total % 500 == 0 {
        let [fill, copy, solid, tex, a8, sw] = gpu_stats();
        let _ = writeln!(
            SerialPort,
            "[metal-gpu] draws={} bcs_fill={} bcs_copy={} rcs_solid={} rcs_tex={} rcs_a8={} sw_fallback={}",
            total, fill, copy, solid, tex, a8, sw
        );
    }
}
impl TexInfo {
    #[inline]
    fn surf_fmt(&self) -> Option<SurfFmt> {
        if self.pixfmt == BGRA {
            Some(SurfFmt::Bgra8)
        } else if self.is_rgba8() {
            Some(SurfFmt::Rgba8)
        } else if self.is_bgr10() {
            Some(SurfFmt::Bgr10A2)
        } else if self.pixfmt == 0x4138_2020 {
            Some(SurfFmt::A8)
        } else {
            None
        }
    }
    fn layout(&self) -> Layout {
        let offset = match self.backing {
            Backing::GpuVa { gva } => (gva & 16383) as usize,
            _ => 0,
        };
        Layout {
            w: self.width,
            h: self.height,
            pitch: self.bpr,
            offset,
        }
    }
    fn quad(&self, dst: [usize; 4], rgba: [f32; 4], blend: bool) -> Quad {
        Quad {
            rt: self.layout(),
            rt_fmt: self.surf_fmt().unwrap_or(SurfFmt::Bgra8),
            tex_fmt: SurfFmt::Bgra8,
            dst,
            scissor: dst,
            rgba,
            uv: [0., 0., 1., 1.],
            linear: false,
            blend: if blend {
                Blend::Premultiplied
            } else {
                Blend::Replace
            },
        }
    }
}
unsafe fn rcs_page(root: u64, depth: u32, tex: &TexInfo, i: usize) -> Option<u64> {
    match tex.backing {
        Backing::GpuVa { gva } => unsafe {
            translate_gpu_va(root, depth, (gva & !16383).checked_add((i as u64) << 14)?)
        },
        _ => unsafe { blt_page(root, depth, tex, i) },
    }
}
unsafe fn gpu_fill(
    root: u64,
    depth: u32,
    t: &TexInfo,
    [x, y, w, h]: [usize; 4],
    color: u32,
) -> bool {
    if (t.pixfmt == BGRA || t.is_bgr10())
        && intel_xe::bcs_fill_ready()
        && intel_xe::bcs_fill_phys_rect(
            |i| unsafe { blt_page(root, depth, t, i) },
            t.bpr,
            x,
            y,
            w,
            h,
            color,
        )
    {
        record(Path::Fill);
        return true;
    }
    false
}

/// Recognize solid buffer-to-texture uploads without sampling the destination.
/// Stop at the first differing word. Ignore row padding and never assume that
/// successive GPU virtual pages have contiguous physical addresses.
unsafe fn upload_color(root: u64, depth: u32, src: &TexInfo) -> Option<u32> {
    let Backing::GpuVa { gva } = src.backing else {
        return None;
    };
    if !intel_xe::bcs_fill_ready()
        || src.pixfmt != BGRA
        || gva & 3 != 0
        || src.bpr & 3 != 0
        || src.width * src.height < 1024
    {
        return None;
    }
    let mut color = None;
    for y in 0..src.height {
        let mut addr = gva.checked_add((y * src.bpr) as u64)?;
        let mut left = src.width;
        while left > 0 {
            let pa = unsafe { translate_gpu_va(root, depth, addr) }?;
            let count = left.min((16384 - (pa as usize & 16383)) / 4);
            if count == 0 || !valid_guest_range(pa, (count * 4) as u64) {
                return None;
            }
            let words = unsafe { core::slice::from_raw_parts(pa as *const u32, count) };
            let value = *color.get_or_insert(words[0]);
            if words.iter().any(|&word| word != value) {
                return None;
            }
            addr = addr.checked_add((count * 4) as u64)?;
            left -= count;
        }
    }
    color
}

unsafe fn gpu_texture(
    root: u64,
    depth: u32,
    target: &TexInfo,
    src: &TexInfo,
    dst: [usize; 4],
    [u, v, s, t]: [f32; 4],
    rgba: [f32; 4],
    blend: bool,
) -> bool {
    let [x, y, r, b] = dst;
    let (w, h) = (r - x, b - y);
    let area = w.saturating_mul(h);
    let glyph = src.pixfmt == 0x4138_2020;
    let Some(rt_fmt) = target.surf_fmt().filter(|&f| f != SurfFmt::A8) else {
        GPU_LAST_REJECT.store(1, Relaxed);
        return false;
    };
    let Some(src_fmt) = src.surf_fmt() else {
        GPU_LAST_REJECT.store(2, Relaxed);
        return false;
    };
    if area < if glyph { 64 } else { 512 } {
        GPU_LAST_REJECT.store(3, Relaxed);
        return false;
    }
    let exact = s - u == w as f32 && t - v == h as f32;
    if exact
        && !glyph
        && src_fmt == rt_fmt
        && !blend
        && rgba == [1.; 4]
        && area >= 1024
        && u == u as usize as f32
        && v == v as usize as f32
        && s <= src.width as f32
        && t <= src.height as f32
        && intel_xe::bcs_copy_ready()
        && intel_xe::bcs_copy_phys_rect(
            |i| unsafe { blt_page(root, depth, src, i) },
            src.bpr,
            u as usize,
            v as usize,
            |i| unsafe { blt_page(root, depth, target, i) },
            target.bpr,
            x,
            y,
            w,
            h,
        )
    {
        record(Path::Copy);
        return true;
    }
    if !xe2_3d::ready() {
        return false;
    }
    let mut q = target.quad(dst, rgba, blend);
    q.rt_fmt = rt_fmt;
    q.tex_fmt = src_fmt;
    let (sw, sh) = (src.width as f32, src.height as f32);
    q.uv = [u / sw, v / sh, s / sw, t / sh];
    q.linear = !exact;
    let dp = |i| unsafe { rcs_page(root, depth, target, i) };
    let sp = |i| unsafe { rcs_page(root, depth, src, i) };
    let ok = if glyph {
        xe2_3d::draw_a8_glyph_phys(q, src.layout(), dp, sp)
    } else {
        xe2_3d::draw_textured_phys(q, src.layout(), dp, sp)
    };
    if ok {
        record(if glyph { Path::Glyph } else { Path::Texture })
    }
    ok
}

struct SwState {
    draw_log_count: u32,
    idx_draw_log_count: u32,
    offscreen_log_count: u32,
    bad_rt_log_count: u32,
    tex12_log_count: u32,
    tex8_log_count: u32,
    mvp_log_count: u32,
    menu_log_count: u32,
    blit_log_count: u32,
    instanced_log_count: u32,
    seen_unknown_ops: [u64; 4],
    seen_psos: [u32; 32],
    seen_pso_count: usize,
    shadow_psos: [u32; 8],
    shadow_pso_count: usize,
    tex_cache_id: [u32; 64],
    tex_cache_gva: [u64; 64],
    tex_cache_w: [u32; 64],
    tex_cache_h: [u32; 64],
    tex_cache_bpr: [u32; 64],
}

static mut SW: SwState = SwState {
    draw_log_count: 0,
    idx_draw_log_count: 0,
    offscreen_log_count: 0,
    bad_rt_log_count: 0,
    tex12_log_count: 0,
    tex8_log_count: 0,
    mvp_log_count: 0,
    menu_log_count: 0,
    blit_log_count: 0,
    instanced_log_count: 0,
    seen_unknown_ops: [0; 4],
    seen_psos: [0; 32],
    seen_pso_count: 0,
    shadow_psos: [0; 8],
    shadow_pso_count: 0,
    tex_cache_id: [0; 64],
    tex_cache_gva: [0; 64],
    tex_cache_w: [0; 64],
    tex_cache_h: [0; 64],
    tex_cache_bpr: [0; 64],
};

#[inline]
fn has_shadow_pso(psos: &[u32], pso_id: u32) -> bool {
    psos.contains(&pso_id)
}

#[inline]
fn is_corner_mask_tex(tex: &TexInfo, has_backdrop_tex4: bool) -> bool {
    if !(tex.is_a8() || tex.is_rg8())
        || tex.width != tex.height
        || tex.width < 10
        || tex.width > 32
    {
        return false;
    }
    // 27x27 A8/RG8 are CoreAnimation's standard rounded-window 9-slice corner/border masks.
    // Smaller square masks (e.g. 14x14 A8 on dropdown menus) pair with a slot-4 backdrop texture.
    tex.width == 27 || tex.is_rg8() || has_backdrop_tex4
}

#[inline]
fn is_stretched_vibrancy_blur(
    is_screen: bool,
    target_w: usize,
    target_h: usize,
    tex: &TexInfo,
    dst_w: f32,
    dst_h: f32,
    du: f32,
    dv: f32,
) -> bool {
    if tex.is_a8() || tex.is_rg8() || tex.width <= 1 || tex.height <= 1 {
        return false;
    }
    // Classic tiny downscaled blur texture (e.g. 74x7 -> 570x28 or 76x7 -> 585x28)
    // stretched across a titlebar/window on screen or on a window-backing RT.
    if (is_screen || (target_w >= 100 && target_h >= 100))
        && tex.height <= 12
        && tex.width >= tex.height.saturating_mul(4)
        && dst_w >= (tex.width as f32) * 3.0
        && dst_h >= (tex.height as f32) * 2.0
    {
        return true;
    }
    if !is_screen {
        return false;
    }
    // Menu-bar vibrancy backdrop sampling a large window texture (e.g. Terminal 585x371,
    // uv=0.02..0.18, 0.00..0.22 -> 94x82 traffic-light crop) squashed into y=0..24 and
    // stretched horizontally across 1280x24 or 143x18 without the GPU blur shader.
    let src_w = if du.abs() <= 1.05 { du.abs() * tex.width as f32 } else { du.abs() };
    let src_h = if dv.abs() <= 1.05 { dv.abs() * tex.height as f32 } else { dv.abs() };
    tex.height >= 64
        && dst_h > 0.0
        && dst_h <= 32.0
        && src_h >= dst_h * 2.0
        && src_h >= 32.0
        && src_w >= 8.0
        && dst_w > src_w * 1.2
}

#[inline]
fn record_shadow_pso(psos: &mut [u32; 8], count: &mut usize, pso_id: u32) {
    if has_shadow_pso(&psos[..*count], pso_id) {
        return;
    }
    if *count < psos.len() {
        psos[*count] = pso_id;
        *count += 1;
    }
}

#[inline]
fn record_new_pso(sw: &mut SwState, pso_id: u32) -> bool {
    for i in 0..sw.seen_pso_count {
        if sw.seen_psos[i] == pso_id {
            return false;
        }
    }
    if sw.seen_pso_count < sw.seen_psos.len() {
        sw.seen_psos[sw.seen_pso_count] = pso_id;
        sw.seen_pso_count += 1;
        true
    } else {
        false
    }
}

unsafe fn cache_tex_dims(res_id: u32, gva: u64, w: u32, h: u32, bpr: u32) {
    let sw = unsafe { &mut *core::ptr::addr_of_mut!(SW) };
    let slot = (res_id as usize) & 63;
    if sw.tex_cache_id[slot] == res_id && sw.tex_cache_gva[slot] == gva {
        sw.tex_cache_w[slot] = sw.tex_cache_w[slot].max(w);
        sw.tex_cache_h[slot] = sw.tex_cache_h[slot].max(h);
        sw.tex_cache_bpr[slot] = sw.tex_cache_bpr[slot].max(bpr);
    } else {
        sw.tex_cache_id[slot] = res_id;
        sw.tex_cache_gva[slot] = gva;
        sw.tex_cache_w[slot] = w;
        sw.tex_cache_h[slot] = h;
        sw.tex_cache_bpr[slot] = bpr;
    }
}

unsafe fn lookup_cached_dims(res_id: u32, gva: u64) -> Option<(usize, usize, usize)> {
    let sw = unsafe { &*core::ptr::addr_of!(SW) };
    let slot = (res_id as usize) & 63;
    if sw.tex_cache_id[slot] == res_id
        && sw.tex_cache_gva[slot] == gva
        && sw.tex_cache_w[slot] > 0
        && sw.tex_cache_h[slot] > 0
    {
        Some((
            sw.tex_cache_w[slot] as usize,
            sw.tex_cache_h[slot] as usize,
            sw.tex_cache_bpr[slot] as usize,
        ))
    } else {
        None
    }
}

/// Resolve a `type=1` Buffer resource ID to `(gpu_va, size)`.
unsafe fn resolve_buffer(root: u64, depth: u32, res_table: u64, res_id: u32) -> Option<(u64, u64)> {
    if res_table == 0 || res_id == 0 {
        return None;
    }
    let entry_va = res_table.wrapping_add((res_id as u64) * 12);
    let w0 = unsafe { read_gpu_u32(root, depth, entry_va) };
    let rtype = w0 & 0xff;
    if rtype != 1 {
        return None;
    }
    let dva = unsafe { read_gpu_u64(root, depth, entry_va + 4) };
    let size = unsafe { read_gpu_u64(root, depth, dva) };
    let pfn = unsafe { read_gpu_u32(root, depth, dva + 8) } as u64;
    if pfn == 0 {
        return None;
    }
    Some((pfn << 14, size))
}

/// Resolve an `IOSurface` `mapping_id` via `iosurf_desc_pt` into a `TexInfo`.
unsafe fn resolve_iosurface(desc_pt: u64, mapping_id: u64) -> Option<TexInfo> {
    let pg_idx = (mapping_id / 32) as usize;
    let pg_off = (mapping_id % 32) * 512;
    if pg_idx >= 4096 || !valid_guest_range(desc_pt, (pg_idx as u64 + 1) * 4) {
        return None;
    }
    let pte = unsafe { core::ptr::read_volatile((desc_pt as *const u32).add(pg_idx)) };
    let pg = ((pte >> 2) as u64) << 14;
    if !valid_guest_range(pg + pg_off, 64) {
        return None;
    }
    let dp = pg + pg_off;
    let pt_pte = unsafe { core::ptr::read_volatile(dp as *const u32) };
    let pt_is_2level = (pt_pte & 3) == 3;
    let surf_pt = ((pt_pte >> 2) as u64) << 14;
    if !valid_guest_range(surf_pt, 16384) {
        return None;
    }
    let pixfmt = unsafe { core::ptr::read_volatile((dp + 0x04) as *const u32) };
    let base_offset = unsafe { core::ptr::read_volatile((dp + 0x08) as *const u32) } as usize;
    let w = (((unsafe { core::ptr::read_volatile((dp + 0x14) as *const u32) }) >> 8) & 0x00FF_FFFF) as usize;
    let h = (((unsafe { core::ptr::read_volatile((dp + 0x18) as *const u32) }) >> 8) & 0x00FF_FFFF) as usize;
    let bpp = bpp_for_fourcc(pixfmt);
    let raw_bpr = unsafe { core::ptr::read_volatile((dp + 0x1c) as *const u32) } as usize;
    let bpr = if bpp == 0 {
        0
    } else if raw_bpr >= w * bpp && raw_bpr <= 65536 {
        raw_bpr
    } else {
        w * bpp
    };
    if w == 0 || h == 0 || w > 4096 || h > 4096 || bpp == 0 {
        return None;
    }
    Some(TexInfo {
        backing: Backing::IoSurface {
            pt_phys: surf_pt,
            pt_is_2level,
            base_offset,
        },
        width: w,
        height: h,
        bpr,
        pixfmt,
    })
}

/// Resolve a `type=2` (Texture) or `type=11` (MapperRefTexture / IOSurface) resource ID.
unsafe fn resolve_texture(
    root: u64,
    depth: u32,
    res_table: u64,
    desc_pt: u64,
    res_id: u32,
) -> Option<TexInfo> {
    if res_table == 0 || res_id == 0 {
        return None;
    }
    let entry_va = res_table.wrapping_add((res_id as u64) * 12);
    let w0 = unsafe { read_gpu_u32(root, depth, entry_va) };
    let rtype = w0 & 0xff;
    let dva = unsafe { read_gpu_u64(root, depth, entry_va + 4) };
    if rtype == 11 {
        let map_id = unsafe { read_gpu_u64(root, depth, dva) };
        return unsafe { resolve_iosurface(desc_pt, map_id) };
    }
    if rtype == 2 || rtype == 12 {
        let pfn = unsafe { read_gpu_u32(root, depth, dva + 8) } as u64;
        if pfn == 0 {
            return None;
        }
        let gva = pfn << 14;
        let desc_bpr = unsafe { read_gpu_u32(root, depth, dva + 0x34) } as usize;
        let desc_w = unsafe { read_gpu_u32(root, depth, dva + 0x3c) } as usize;
        let desc_h = unsafe { read_gpu_u32(root, depth, dva + 0x40) } as usize;
        if rtype == 12 {
            let sw = unsafe { &mut *core::ptr::addr_of_mut!(SW) };
            if sw.tex12_log_count < 4 {
                sw.tex12_log_count += 1;
                let mut com = SerialPort;
                let _ = write!(com, "[metal-sw] TEX12 id=0x{:x} dva=0x{:x} w=", res_id, dva);
                for k in 0..20u64 {
                    let _ = write!(com, "{:x},", unsafe { read_gpu_u32(root, depth, dva + k * 4) });
                }
                let _ = writeln!(com);
            }
        }
        let (w, h, bpr, pixfmt) = if desc_w > 0 && desc_w <= 4096 && desc_h > 0 && desc_h <= 4096 {
            let (pixfmt, bpp) = if desc_bpr >= desc_w && desc_bpr < desc_w * 2 {
                (0x4138_2020, 1)
            } else if desc_bpr >= desc_w * 8 && desc_bpr <= 65536 {
                (RGBA16F, 8)
            } else {
                (BGRA, 4)
            };
            let bpr = if desc_bpr >= desc_w * bpp && desc_bpr <= 65536 {
                desc_bpr
            } else if let Some((cw, ch, cbpr)) = unsafe { lookup_cached_dims(res_id, gva) } {
                if cw == desc_w && ch == desc_h && cbpr >= desc_w * bpp {
                    cbpr
                } else {
                    desc_w * bpp
                }
            } else {
                desc_w * bpp
            };
            (desc_w, desc_h, bpr, pixfmt)
        } else if let Some((cw, ch, cbpr)) = unsafe { lookup_cached_dims(res_id, gva) } {
            let (pixfmt, bpp) = if cbpr >= cw && cbpr < cw * 2 {
                (0x4138_2020, 1)
            } else if cbpr >= cw * 8 && cbpr <= 65536 {
                (RGBA16F, 8)
            } else {
                (BGRA, 4)
            };
            let bpr = if cbpr >= cw * bpp && cbpr <= 65536 { cbpr } else { cw * bpp };
            (cw, ch, bpr, pixfmt)
        } else {
            let w = desc_w.min(4096);
            let h = if desc_h > 0 && desc_h <= 4096 { desc_h } else { w };
            let (pixfmt, bpp) = if w > 0 && desc_bpr >= w && desc_bpr < w * 2 {
                (0x4138_2020, 1)
            } else if w > 0 && desc_bpr >= w * 8 && desc_bpr <= 65536 {
                (RGBA16F, 8)
            } else {
                (BGRA, 4)
            };
            let bpr = if desc_bpr >= w * bpp && desc_bpr <= 65536 { desc_bpr } else { w * bpp };
            (w, h, bpr, pixfmt)
        };
        if w == 0 || h == 0 {
            return None;
        }
        return Some(TexInfo {
            backing: Backing::GpuVa { gva },
            width: w,
            height: h,
            bpr,
            pixfmt,
        });
    }
    if rtype == 8 {
        // Child resource (`AppleParavirtResource::addChildResource`):
        // - op=0x09 (sz=0x40): MTLBuffer::newTextureWithDescriptor:offset:bytesPerRow:
        //     +0x0c parent_buf_id (u32), +0x10 byte_offset (u64), +0x18 bytesPerRow (u64),
        //     +0x20 aligned V1 APVTextureDescriptor (+0x00 u32 flags|usage<<8|mtl_pf<<16, +0x04 w u32, +0x08 h u32)
        // - op=0x07 (sz=0x14) / 0x08 (sz=0x34) / 0x1b (sz=0x38): MTLTexture::newTextureViewWithPixelFormat:
        //     +0x0c parent_tex_id (u32), +0x10 view_mtl_pf (u16)
        // - op=0x15 (sz=0x3c): MTLHeap::newTextureWithDescriptor:offset:
        //     +0x0c heap_id (u32), +0x10 aligned V1 APVTextureDescriptor, +0x34 offset (u64)
        let cop = unsafe { read_gpu_u32(root, depth, dva) };
        let csz = unsafe { read_gpu_u32(root, depth, dva + 4) };
        let parent_id = unsafe { read_gpu_u32(root, depth, dva + 0x0c) };
        let sw = unsafe { &mut *core::ptr::addr_of_mut!(SW) };
        if cop == 0x09 && csz >= 0x40 {
            let byte_off = unsafe { read_gpu_u64(root, depth, dva + 0x10) };
            let raw_bpr = unsafe { read_gpu_u64(root, depth, dva + 0x18) } as usize;
            let td = dva + 0x20;
            let td0 = unsafe { read_gpu_u32(root, depth, td) };
            let mtl_pf = ((td0 >> 16) & 0xffff) as u16;
            let w = (unsafe { read_gpu_u32(root, depth, td + 4) } as usize).min(4096);
            let h = (unsafe { read_gpu_u32(root, depth, td + 8) } as usize).min(4096);
            if sw.tex8_log_count < 8 {
                sw.tex8_log_count += 1;
                let _ = writeln!(
                    SerialPort,
                    "[metal-sw] TEX8 id=0x{:x} op=0x{:x} parent=0x{:x} off=0x{:x} bpr={} {}x{} mtl_pf={}",
                    res_id, cop, parent_id, byte_off, raw_bpr, w, h, mtl_pf
                );
            }
            let Some((buf_gva, _)) = (unsafe { resolve_buffer(root, depth, res_table, parent_id) }) else {
                return None;
            };
            if w == 0 || h == 0 {
                return None;
            }
            let pixfmt = mtl_pf_to_fourcc(mtl_pf);
            let bpp = bpp_for_fourcc(pixfmt);
            let bpr = if bpp == 0 {
                0
            } else if raw_bpr >= w * bpp && raw_bpr <= 65536 {
                raw_bpr
            } else {
                w * bpp
            };
            return Some(TexInfo {
                backing: Backing::GpuVa { gva: buf_gva.wrapping_add(byte_off) },
                width: w,
                height: h,
                bpr,
                pixfmt,
            });
        } else if (cop == 0x07 || cop == 0x08 || cop == 0x1b) && parent_id != 0 && parent_id != res_id {
            let view_pf = unsafe { read_gpu_u16_unaligned(root, depth, dva + 0x10) };
            if sw.tex8_log_count < 8 {
                sw.tex8_log_count += 1;
                let _ = writeln!(
                    SerialPort,
                    "[metal-sw] TEX8-VIEW id=0x{:x} op=0x{:x} sz=0x{:x} parent=0x{:x} pf={}",
                    res_id, cop, csz, parent_id, view_pf
                );
            }
            let mut tex = unsafe { resolve_texture(root, depth, res_table, desc_pt, parent_id) }?;
            if view_pf != 0 {
                tex.pixfmt = mtl_pf_to_fourcc(view_pf);
            }
            return Some(tex);
        } else if cop == 0x15 && csz >= 0x3c && parent_id != 0 {
            let td = dva + 0x10;
            let td0 = unsafe { read_gpu_u32(root, depth, td) };
            let mtl_pf = ((td0 >> 16) & 0xffff) as u16;
            let w = (unsafe { read_gpu_u32(root, depth, td + 4) } as usize).min(4096);
            let h = (unsafe { read_gpu_u32(root, depth, td + 8) } as usize).min(4096);
            let heap_off = unsafe { read_gpu_u64(root, depth, dva + 0x34) };
            if sw.tex8_log_count < 8 {
                sw.tex8_log_count += 1;
                let _ = writeln!(
                    SerialPort,
                    "[metal-sw] TEX8-HEAP id=0x{:x} heap=0x{:x} off=0x{:x} {}x{} mtl_pf={}",
                    res_id, parent_id, heap_off, w, h, mtl_pf
                );
            }
            let h_entry = res_table.wrapping_add((parent_id as u64) * 12);
            let h_dva = unsafe { read_gpu_u64(root, depth, h_entry + 4) };
            let pfn = unsafe { read_gpu_u32(root, depth, h_dva + 8) } as u64;
            if pfn != 0 && w > 0 && h > 0 {
                let pixfmt = mtl_pf_to_fourcc(mtl_pf);
                let bpp = bpp_for_fourcc(pixfmt);
                return Some(TexInfo {
                    backing: Backing::GpuVa { gva: (pfn << 14).wrapping_add(heap_off) },
                    width: w,
                    height: h,
                    bpr: w * bpp,
                    pixfmt,
                });
            }
        } else if sw.tex8_log_count < 8 {
            sw.tex8_log_count += 1;
            let mut com = SerialPort;
            let _ = write!(com, "[metal-sw] TEX8-UNK id=0x{:x} dva=0x{:x} w=", res_id, dva);
            for k in 0..16u64 {
                let _ = write!(com, "{:x},", unsafe { read_gpu_u32(root, depth, dva + k * 4) });
            }
            let _ = writeln!(com);
        }
        return None;
    }
    None
}

/// Fast single-entry 16 KiB page cache for sequential scanline reads/writes.
struct PageCache {
    last_pg_idx: usize,
    last_pg_phys: u64,
}

/// Resolve a 16 KiB IOSurface page index via 1-level or 2-level page table.
#[inline]
unsafe fn resolve_iosurf_page_phys(pt_phys: u64, pt_is_2level: bool, pg_idx: usize) -> Option<u64> {
    if !valid_guest_range(pt_phys, 16384) {
        return None;
    }
    let pte = if pt_is_2level {
        let l1_idx = pg_idx >> 12;
        let l2_idx = pg_idx & 0xFFF;
        if l1_idx >= 4096 {
            return None;
        }
        let l1_pte = unsafe { core::ptr::read_volatile((pt_phys as *const u32).add(l1_idx)) };
        let l2_pt = ((l1_pte >> 2) as u64) << 14;
        if l1_pte == 0 || !valid_guest_range(l2_pt, 16384) {
            return None;
        }
        unsafe { core::ptr::read_volatile((l2_pt as *const u32).add(l2_idx)) }
    } else {
        if pg_idx >= 4096 {
            return None;
        }
        unsafe { core::ptr::read_volatile((pt_phys as *const u32).add(pg_idx)) }
    };
    if pte == 0 {
        return None;
    }
    let pg = ((pte >> 2) as u64) << 14;
    if valid_guest_range(pg, 16384) {
        Some(pg)
    } else {
        None
    }
}

impl PageCache {
    #[inline]
    const fn new() -> Self {
        Self {
            last_pg_idx: usize::MAX,
            last_pg_phys: 0,
        }
    }

    #[inline]
    unsafe fn resolve_addr(&mut self, root: u64, depth: u32, tex: &TexInfo, byte_off: usize) -> Option<u64> {
        let (adj_off, base_gva) = match tex.backing {
            Backing::GpuVa { gva } => (((gva & 0x3fff) as usize) + byte_off, gva & !0x3fff),
            Backing::IoSurface { base_offset, .. } => (base_offset.saturating_add(byte_off), 0),
            Backing::None => (byte_off, 0),
        };
        let pg_idx = adj_off >> 14;
        let pg_off = adj_off & 0x3fff;
        if pg_idx == self.last_pg_idx {
            return if self.last_pg_phys != 0 {
                Some(self.last_pg_phys + pg_off as u64)
            } else {
                None
            };
        }
        let pg_phys = match tex.backing {
            Backing::None => 0,
            Backing::GpuVa { .. } => unsafe {
                translate_gpu_va(root, depth, base_gva.wrapping_add((pg_idx as u64) << 14)).unwrap_or(0) & !0x3fff
            },
            Backing::IoSurface { pt_phys, pt_is_2level, .. } => {
                unsafe { resolve_iosurf_page_phys(pt_phys, pt_is_2level, pg_idx).unwrap_or(0) }
            }
        };
        self.last_pg_idx = pg_idx;
        self.last_pg_phys = pg_phys;
        if pg_phys != 0 {
            Some(pg_phys + pg_off as u64)
        } else {
            None
        }
    }
}

#[inline]
fn f16_to_u8(h: u16) -> u8 {
    if (h & 0x8000) != 0 {
        return 0;
    }
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x3FF) as u32;
    if exp == 31 {
        return if frac != 0 { 0 } else { 255 };
    }
    if exp == 0 {
        return 0;
    }
    let e = exp - 15;
    if e >= 0 {
        return 255;
    }
    if e < -10 {
        return 0;
    }
    let shift = (-e + 10) as u32;
    let m = 1024 + frac;
    ((m * 255 + (1 << (shift - 1))) >> shift).min(255) as u8
}

#[inline]
fn u8_to_f16(v: u8) -> u16 {
    if v == 0 {
        return 0x0000;
    }
    if v == 255 {
        return 0x3C00;
    }
    let ratio = ((v as u32) << 24) / 255;
    let msb = 31 - ratio.leading_zeros();
    let exp = msb + 15 - 24;
    let frac = (ratio >> (msb - 10)) & 0x3FF;
    ((exp << 10) | frac) as u16
}

#[inline]
fn xr10_to_u8(v10: u32) -> u8 {
    (((v10 & 0x3FF) as i32 - 384) * 255 / 510).clamp(0, 255) as u8
}

#[inline]
fn u8_to_xr10(v: u8) -> u32 {
    384 + (v as u32) * 2
}

#[inline]
fn unpack_pixel(raw: u32, is_bgr10: bool) -> (u8, u8, u8, u8) {
    if is_bgr10 {
        (
            ((raw >> 2) & 0xff) as u8,
            ((raw >> 12) & 0xff) as u8,
            ((raw >> 22) & 0xff) as u8,
            (((raw >> 30) & 3) * 85) as u8,
        )
    } else {
        ((raw & 0xff) as u8, ((raw >> 8) & 0xff) as u8, ((raw >> 16) & 0xff) as u8, ((raw >> 24) & 0xff) as u8)
    }
}

#[inline]
fn pack_pixel(b: u8, g: u8, r: u8, a: u8, is_bgr10: bool) -> u32 {
    if is_bgr10 {
        let r10 = ((r as u32) << 2) | ((r as u32) >> 6);
        let g10 = ((g as u32) << 2) | ((g as u32) >> 6);
        let b10 = ((b as u32) << 2) | ((b as u32) >> 6);
        let a2 = ((a as u32 + 42) / 85).min(3);
        (a2 << 30) | (r10 << 20) | (g10 << 10) | b10
    } else {
        ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
    }
}

#[inline]
fn pack_u32_for_tex(b: u8, g: u8, r: u8, a: u8, tex: &TexInfo) -> u32 {
    if tex.is_bgr10() {
        pack_pixel(b, g, r, a, true)
    } else if tex.is_rgb10a2() {
        pack_pixel(r, g, b, a, true)
    } else if tex.is_bgr10_xr() {
        (0x3u32 << 30) | (u8_to_xr10(r) << 20) | (u8_to_xr10(g) << 10) | u8_to_xr10(b)
    } else if tex.is_rgba8() {
        pack_pixel(r, g, b, a, false)
    } else {
        pack_pixel(b, g, r, a, false)
    }
}

#[inline]
unsafe fn read_texel(spa: u64, tex: &TexInfo) -> (u8, u8, u8, u8) {
    if tex.is_a8() {
        let v = unsafe { *(spa as *const u8) };
        (v, v, v, v)
    } else if tex.is_rg8() {
        let r = unsafe { *(spa as *const u8) };
        let a = unsafe { *((spa + 1) as *const u8) };
        (r, r, r, a)
    } else if tex.is_rgba16f() {
        let r = unsafe { core::ptr::read_unaligned(spa as *const u16) };
        let g = unsafe { core::ptr::read_unaligned((spa + 2) as *const u16) };
        let b = unsafe { core::ptr::read_unaligned((spa + 4) as *const u16) };
        let a = unsafe { core::ptr::read_unaligned((spa + 6) as *const u16) };
        (f16_to_u8(b), f16_to_u8(g), f16_to_u8(r), f16_to_u8(a))
    } else if tex.is_bgra10_xr() {
        let b16 = unsafe { core::ptr::read_unaligned(spa as *const u16) } as u32;
        let g16 = unsafe { core::ptr::read_unaligned((spa + 2) as *const u16) } as u32;
        let r16 = unsafe { core::ptr::read_unaligned((spa + 4) as *const u16) } as u32;
        let a16 = unsafe { core::ptr::read_unaligned((spa + 6) as *const u16) } as u32;
        (
            xr10_to_u8(b16 >> 6),
            xr10_to_u8(g16 >> 6),
            xr10_to_u8(r16 >> 6),
            xr10_to_u8(a16 >> 6),
        )
    } else if tex.is_bgr10_xr() {
        let raw = unsafe { core::ptr::read_unaligned(spa as *const u32) };
        (
            xr10_to_u8(raw & 0x3FF),
            xr10_to_u8((raw >> 10) & 0x3FF),
            xr10_to_u8((raw >> 20) & 0x3FF),
            255,
        )
    } else if tex.is_rgb10a2() {
        let (r, g, b, a) = unpack_pixel(unsafe { core::ptr::read_unaligned(spa as *const u32) }, true);
        (b, g, r, a)
    } else if tex.is_bgr10() {
        unpack_pixel(unsafe { core::ptr::read_unaligned(spa as *const u32) }, true)
    } else if tex.is_rgba8() {
        let (r, g, b, a) = unpack_pixel(unsafe { core::ptr::read_unaligned(spa as *const u32) }, false);
        (b, g, r, a)
    } else {
        unpack_pixel(unsafe { core::ptr::read_unaligned(spa as *const u32) }, false)
    }
}

#[inline]
fn mul_div_255(x: u32, inv: u32) -> u32 {
    let t = x * inv + 128;
    (t + (t >> 8)) >> 8
}

#[inline]
unsafe fn write_pixel_cached(
    root: u64,
    depth: u32,
    tex: &TexInfo,
    cache: &mut PageCache,
    x: usize,
    y: usize,
    sb: u8,
    sg: u8,
    sr: u8,
    sa: u8,
    blend: bool,
) {
    let bpp = tex.bpp();
    if bpp == 0 || x >= tex.width || y >= tex.height || (blend && sa == 0) {
        return;
    }
    let Some(dst_pa) = (unsafe { cache.resolve_addr(root, depth, tex, y * tex.bpr + x * bpp) }) else {
        return;
    };

    if bpp == 1 {
        let src_ch = if tex.pixfmt == 0x5238_2020 { sr } else { sa };
        let out = if blend && sa < 255 {
            let da = unsafe { *(dst_pa as *const u8) } as u32;
            ((src_ch as u32) + mul_div_255(da, (255 - sa) as u32)).min(255) as u8
        } else {
            src_ch
        };
        unsafe { *(dst_pa as *mut u8) = out };
        return;
    }
    if bpp == 2 {
        let (fr, fa) = if blend && sa < 255 {
            let dr = unsafe { *(dst_pa as *const u8) } as u32;
            let da = unsafe { *((dst_pa + 1) as *const u8) } as u32;
            let inv = (255 - sa) as u32;
            (
                ((sr as u32) + mul_div_255(dr, inv)).min(255) as u8,
                ((sa as u32) + mul_div_255(da, inv)).min(255) as u8,
            )
        } else {
            (sr, sa)
        };
        unsafe {
            *(dst_pa as *mut u8) = fr;
            *((dst_pa + 1) as *mut u8) = fa;
        }
        return;
    }
    let (fb, fg, fr, fa) = if blend && sa < 255 {
        let (db, dg, dr, da) = unsafe { read_texel(dst_pa, tex) };
        let inv = (255 - sa) as u32;
        (
            ((sb as u32) + mul_div_255(db as u32, inv)).min(255) as u8,
            ((sg as u32) + mul_div_255(dg as u32, inv)).min(255) as u8,
            ((sr as u32) + mul_div_255(dr as u32, inv)).min(255) as u8,
            ((sa as u32) + mul_div_255(da as u32, inv)).min(255) as u8,
        )
    } else {
        (sb, sg, sr, sa)
    };
    if bpp == 8 {
        if tex.is_rgba16f() {
            unsafe {
                core::ptr::write_unaligned(dst_pa as *mut u16, u8_to_f16(fr));
                core::ptr::write_unaligned((dst_pa + 2) as *mut u16, u8_to_f16(fg));
                core::ptr::write_unaligned((dst_pa + 4) as *mut u16, u8_to_f16(fb));
                core::ptr::write_unaligned((dst_pa + 6) as *mut u16, u8_to_f16(fa));
            }
        } else {
            unsafe {
                core::ptr::write_unaligned(dst_pa as *mut u16, (u8_to_xr10(fb) << 6) as u16);
                core::ptr::write_unaligned((dst_pa + 2) as *mut u16, (u8_to_xr10(fg) << 6) as u16);
                core::ptr::write_unaligned((dst_pa + 4) as *mut u16, (u8_to_xr10(fr) << 6) as u16);
                core::ptr::write_unaligned((dst_pa + 6) as *mut u16, (u8_to_xr10(fa) << 6) as u16);
            }
        }
        return;
    }
    let out_px = pack_u32_for_tex(fb, fg, fr, fa, tex);
    unsafe { core::ptr::write_unaligned(dst_pa as *mut u32, out_px) };
}

/// Clear a full render target texture to `(b, g, r, a)`.
unsafe fn tex_clear(root: u64, depth: u32, tex: &TexInfo, b: u8, g: u8, r: u8, a: u8) {
    let bpp = tex.bpp();
    if bpp == 0 || tex.is_unknown() {
        return;
    }
    let packed = pack_u32_for_tex(b, g, r, a, tex);
    if bpp == 4 && unsafe { gpu_fill(root, depth, tex, [0, 0, tex.width, tex.height], packed) } {
        return;
    }
    record(Path::Software);
    let zero_clear = b == 0 && g == 0 && r == 0 && a == 0;
    let total_bytes = tex.height.saturating_mul(tex.bpr);
    let pages = (total_bytes + 16383) >> 14;
    match tex.backing {
        Backing::IoSurface { pt_phys, pt_is_2level, base_offset } => {
            if base_offset == 0 && (bpp == 4 || bpp == 1 || zero_clear) {
                for pg_idx in 0..pages.min(4096) {
                    let page_bytes = total_bytes.saturating_sub(pg_idx * 16384).min(16384);
                    if page_bytes == 0 {
                        break;
                    }
                    if let Some(pg) = unsafe { resolve_iosurf_page_phys(pt_phys, pt_is_2level, pg_idx) } {
                        if valid_guest_range(pg, page_bytes as u64) {
                            if zero_clear {
                                unsafe { core::ptr::write_bytes(pg as *mut u8, 0, page_bytes) };
                            } else if bpp == 4 {
                                let dst = pg as *mut u32;
                                for i in 0..(page_bytes / 4) {
                                    unsafe { *dst.add(i) = packed };
                                }
                            } else if bpp == 1 {
                                let fill_b = if tex.pixfmt == 0x5238_2020 { r } else { a };
                                unsafe { core::ptr::write_bytes(pg as *mut u8, fill_b, page_bytes) };
                            }
                        }
                    }
                }
            } else {
                let mut cache = PageCache::new();
                for y in 0..tex.height {
                    for x in 0..tex.width {
                        unsafe { write_pixel_cached(root, depth, tex, &mut cache, x, y, b, g, r, a, false) };
                    }
                }
            }
        }
        Backing::GpuVa { gva } => {
            if (gva & 0x3fff) == 0 && (bpp == 4 || bpp == 1 || zero_clear) {
                for pg_idx in 0..pages.min(4096) {
                    let page_bytes = total_bytes.saturating_sub(pg_idx * 16384).min(16384);
                    if page_bytes == 0 {
                        break;
                    }
                    if let Some(pg) = unsafe { translate_gpu_va(root, depth, gva.wrapping_add((pg_idx as u64) << 14)) } {
                        if valid_guest_range(pg, page_bytes as u64) {
                            if zero_clear {
                                unsafe { core::ptr::write_bytes(pg as *mut u8, 0, page_bytes) };
                            } else if bpp == 4 {
                                let dst = pg as *mut u32;
                                for i in 0..(page_bytes / 4) {
                                    unsafe { *dst.add(i) = packed };
                                }
                            } else if bpp == 1 {
                                let fill_b = if tex.pixfmt == 0x5238_2020 { r } else { a };
                                unsafe { core::ptr::write_bytes(pg as *mut u8, fill_b, page_bytes) };
                            }
                        }
                    }
                }
            } else {
                let mut cache = PageCache::new();
                for y in 0..tex.height {
                    for x in 0..tex.width {
                        unsafe { write_pixel_cached(root, depth, tex, &mut cache, x, y, b, g, r, a, false) };
                    }
                }
            }
        }
        Backing::None => {}
    }
}

/// Fast solid-color rectangle fill into `target`.
unsafe fn blt_page(root: u64, depth: u32, tex: &TexInfo, i: usize) -> Option<u64> {
    match tex.backing {
        Backing::GpuVa { gva } if gva & 0x3fff == 0 =>
            unsafe { translate_gpu_va(root, depth, gva.checked_add((i as u64) << 14)?) },
        Backing::IoSurface { pt_phys, pt_is_2level, base_offset: 0 } => {
            unsafe { resolve_iosurf_page_phys(pt_phys, pt_is_2level, i) }
        }
        _ => None,
    }
}

unsafe fn fill_solid_rect(
    root: u64,
    depth: u32,
    target: &TexInfo,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    b: u8,
    g: u8,
    r: u8,
    a: u8,
    blend: bool,
) {
    let x0 = x0.min(target.width);
    let x1 = x1.min(target.width);
    let y0 = y0.min(target.height);
    let y1 = y1.min(target.height);
    if target.bpp() == 0 || x1 <= x0 || y1 <= y0 || (blend && a == 0) {
        return;
    }
    let mut dst_cache = PageCache::new();
    let is_bgr10 = target.is_bgr10();
    let packed = pack_u32_for_tex(b, g, r, a, target);
    let opaque = !blend || a == 255;
    let area = (x1 - x0).saturating_mul(y1 - y0);
    if opaque && area >= 1024 && unsafe {
        gpu_fill(root, depth, target, [x0, y0, x1-x0, y1-y0], packed)
    } {
        return;
    }
    if !opaque
        && (target.pixfmt == BGRA || (is_bgr10 && xe2_3d::bgr10_ready()))
        && area >= 512
        && xe2_3d::ready()
    {
        let rgba = [r,g,b,a].map(|c| c as f32 / 255.);
        let q = target.quad([x0,y0,x1,y1], rgba, true);
        if xe2_3d::draw_solid_phys(q, |i| unsafe { rcs_page(root,depth,target,i) }) {
            record(Path::Solid);
            return;
        }
    }
    record(Path::Software);
    for y in y0..y1 {
        let row_off = y * target.bpr;
        if opaque && target.bpp() == 4 {
            let mut x = x0;
            while x < x1 {
                let byte_off = row_off + x * 4;
                let adj_off = match target.backing {
                    Backing::GpuVa { gva } => ((gva & 0x3fff) as usize) + byte_off,
                    _ => byte_off,
                };
                if let Some(pa) = unsafe { dst_cache.resolve_addr(root, depth, target, byte_off) } {
                    let span = ((0x4000 - ((pa as usize) & 0x3fff)) >> 2).min(x1 - x);
                    if span > 0 && (pa & 3) == 0 && valid_guest_range(pa, (span * 4) as u64) {
                        let dst = pa as *mut u32;
                        for i in 0..span {
                            unsafe { *dst.add(i) = packed };
                        }
                        x += span;
                    } else {
                        if valid_guest_range(pa, 4) {
                            unsafe { core::ptr::write_unaligned(pa as *mut u32, packed) };
                        }
                        x += 1;
                    }
                } else {
                    let skip = ((0x4000 - (adj_off & 0x3fff)) >> 2).min(x1 - x).max(1);
                    x += skip;
                }
            }
        } else {
            for x in x0..x1 {
                unsafe { write_pixel_cached(root, depth, target, &mut dst_cache, x, y, b, g, r, a, blend) };
            }
        }
    }
}

/// Blit a 2D textured quad `[x0..x1, y0..y1]` sampling `src_tex` over pixel-space UV `[su0..su1, sv0..sv1]`.
unsafe fn blit_textured_rect(
    root: u64,
    depth: u32,
    target: &TexInfo,
    src_tex: &TexInfo,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    su0: f32,
    sv0: f32,
    su1: f32,
    sv1: f32,
    tint: [f32;4],
    blend: bool,
) {
    let x0 = x0.min(target.width);
    let x1 = x1.min(target.width);
    let y0 = y0.min(target.height);
    let y1 = y1.min(target.height);
    let dw = x1.saturating_sub(x0);
    let dh = y1.saturating_sub(y0);
    if target.bpp() == 0 || src_tex.bpp() == 0 || dw == 0 || dh == 0 || src_tex.width == 0 || src_tex.height == 0 {
        return;
    }

    let mut src_cache = PageCache::new();
    let mut dst_cache = PageCache::new();

    if unsafe { gpu_texture(root,depth,target,src_tex,[x0,y0,x1,y1],
        [su0,sv0,su1,sv1],tint,blend) } {
        return;
    }
    record(Path::Software);
    // Ultra-fast 1:1 raw copy path (e.g. WindowServer backbuffer damage-region copy DRAW#7)
    let is_1to1 = !blend
        && src_tex.pixfmt == target.pixfmt
        && src_tex.bpp() == 4
        && ((su1 - su0) - (dw as f32)).abs() < 0.5
        && ((sv1 - sv0) - (dh as f32)).abs() < 0.5
        && tint == [1.;4];
    if is_1to1 {
        let sx_base = (su0.max(0.0) as usize).min(src_tex.width.saturating_sub(1));
        let sy_base = (sv0.max(0.0) as usize).min(src_tex.height.saturating_sub(1));
        let copy_w = dw.min(src_tex.width.saturating_sub(sx_base));
        let copy_h = dh.min(src_tex.height.saturating_sub(sy_base));
        for dy in 0..copy_h {
            let s_row = (sy_base + dy) * src_tex.bpr;
            let d_row = (y0 + dy) * target.bpr;
            let mut dx = 0usize;
            while dx < copy_w {
                let s_off = s_row + (sx_base + dx) * 4;
                let d_off = d_row + (x0 + dx) * 4;
                let s_adj = match src_tex.backing {
                    Backing::GpuVa { gva } => ((gva & 0x3fff) as usize) + s_off,
                    _ => s_off,
                };
                let d_adj = match target.backing {
                    Backing::GpuVa { gva } => ((gva & 0x3fff) as usize) + d_off,
                    _ => d_off,
                };
                if let (Some(spa), Some(dpa)) = (
                    unsafe { src_cache.resolve_addr(root, depth, src_tex, s_off) },
                    unsafe { dst_cache.resolve_addr(root, depth, target, d_off) },
                ) {
                    let s_span = (0x4000 - ((spa as usize) & 0x3fff)) >> 2;
                    let d_span = (0x4000 - ((dpa as usize) & 0x3fff)) >> 2;
                    let span = s_span.min(d_span).min(copy_w - dx);
                    if span > 0
                        && valid_guest_range(spa, (span * 4) as u64)
                        && valid_guest_range(dpa, (span * 4) as u64)
                    {
                        unsafe { core::ptr::copy(spa as *const u8, dpa as *mut u8, span * 4) };
                        dx += span;
                    } else {
                        if valid_guest_range(spa, 4) && valid_guest_range(dpa, 4) {
                            unsafe { core::ptr::copy(spa as *const u8, dpa as *mut u8, 4) };
                        }
                        dx += 1;
                    }
                } else {
                    let s_skip = (0x4000 - (s_adj & 0x3fff)) >> 2;
                    let d_skip = (0x4000 - (d_adj & 0x3fff)) >> 2;
                    dx += s_skip.min(d_skip).min(copy_w - dx).max(1);
                }
            }
        }
        return;
    }

    let src_bpp = src_tex.bpp();
    let du = (su1 - su0) / (dw as f32);
    let dv = (sv1 - sv0) / (dh as f32);
    let [rm,gm,bm,am] = tint.map(|v| (v.clamp(0.,1.)*255.+0.5) as u32);
    for dy in 0..dh {
        let sy_f = sv0 + (dy as f32 + 0.5) * dv;
        let sy = (sy_f.max(0.0) as usize).min(src_tex.height - 1);
        let s_row = sy * src_tex.bpr;
        for dx in 0..dw {
            let sx_f = su0 + (dx as f32 + 0.5) * du;
            let sx = (sx_f.max(0.0) as usize).min(src_tex.width - 1);
            if let Some(spa) = unsafe { src_cache.resolve_addr(root, depth, src_tex, s_row + sx * src_bpp) } {
                let (mut sb, mut sg, mut sr, mut sa) = unsafe { read_texel(spa, src_tex) };
                let mul = |v:u8, k:u32| ((v as u32*k+127)/255) as u8;
                (sb,sg,sr,sa) = (mul(sb,bm),mul(sg,gm),mul(sr,rm),mul(sa,am));
                unsafe {
                    write_pixel_cached(
                        root,
                        depth,
                        target,
                        &mut dst_cache,
                        x0 + dx,
                        y0 + dy,
                        sb,
                        sg,
                        sr,
                        sa,
                        blend,
                    );
                }
            }
        }
    }
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Returns `true` iff two consecutive triangles `((xs[0..3], ys[0..3]), (xs[3..6], ys[3..6]))`
/// form a complementary axis-aligned rectangle `[min_x..max_x, min_y..max_y]` sharing a diagonal.
/// Rejects duplicate copies of the same right triangle (which have equal cross-product sum
/// `2 * rect_area`, but cover only 3 corners and shift the 6-vertex centroid to `(1/3, 1/3)`).
/// Verify a complementary quad has axis-aligned UVs and return `(u_min_x, v_min_y, u_max_x, v_max_y)`
/// from the actual corner vertices (preserving flipped UVs; returning `None` for rotated/skewed UVs
/// so callers fall back to exact barycentric triangle rasterization).
#[inline]
fn axis_aligned_quad_uv(
    xs: &[f32; 6],
    ys: &[f32; 6],
    us: &[f32; 6],
    vs: &[f32; 6],
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
) -> Option<(f32, f32, f32, f32)> {
    let w = max_x - min_x;
    let h = max_y - min_y;
    let tol_x = w * 0.03 + 0.5;
    let tol_y = h * 0.03 + 0.5;
    let mut u_l: Option<f32> = None;
    let mut u_r: Option<f32> = None;
    let mut v_t: Option<f32> = None;
    let mut v_b: Option<f32> = None;
    let uv_tol = 1e-2f32;
    for i in 0..6 {
        let near_l = (xs[i] - min_x).abs() <= tol_x;
        let near_r = (xs[i] - max_x).abs() <= tol_x;
        let near_t = (ys[i] - min_y).abs() <= tol_y;
        let near_b = (ys[i] - max_y).abs() <= tol_y;
        if near_l {
            if let Some(prev) = u_l {
                if (prev - us[i]).abs() > uv_tol { return None; }
            } else {
                u_l = Some(us[i]);
            }
        } else if near_r {
            if let Some(prev) = u_r {
                if (prev - us[i]).abs() > uv_tol { return None; }
            } else {
                u_r = Some(us[i]);
            }
        }
        if near_t {
            if let Some(prev) = v_t {
                if (prev - vs[i]).abs() > uv_tol { return None; }
            } else {
                v_t = Some(vs[i]);
            }
        } else if near_b {
            if let Some(prev) = v_b {
                if (prev - vs[i]).abs() > uv_tol { return None; }
            } else {
                v_b = Some(vs[i]);
            }
        }
    }
    Some((u_l?, v_t?, u_r?, v_b?))
}

#[inline]
fn is_complementary_quad(
    xs: &[f32; 6],
    ys: &[f32; 6],
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    area1: f32,
    area2: f32,
) -> bool {
    let w = max_x - min_x;
    let h = max_y - min_y;
    let rect_area = w * h;
    if !(rect_area > 0.1)
        || (area1 - rect_area).abs() > rect_area * 0.02 + 1.5
        || (area2 - rect_area).abs() > rect_area * 0.02 + 1.5
    {
        return false;
    }
    let tol_x = w * 0.03 + 0.5;
    let tol_y = h * 0.03 + 0.5;
    let mut corners = 0u8;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    for i in 0..6 {
        let x = xs[i];
        let y = ys[i];
        let near_l = (x - min_x).abs() <= tol_x;
        let near_r = (x - max_x).abs() <= tol_x;
        let near_t = (y - min_y).abs() <= tol_y;
        let near_b = (y - max_y).abs() <= tol_y;
        if !(near_l || near_r) || !(near_t || near_b) {
            return false;
        }
        let cx = u8::from(near_r && !near_l);
        let cy = u8::from(near_b && !near_t);
        corners |= 1u8 << ((cy << 1) | cx);
        sum_x += x;
        sum_y += y;
    }
    let mid_x = (min_x + max_x) * 0.5;
    let mid_y = (min_y + max_y) * 0.5;
    (corners == 0xF || w <= tol_x || h <= tol_y)
        && ((sum_x / 6.0) - mid_x).abs() <= tol_x
        && ((sum_y / 6.0) - mid_y).abs() <= tol_y
}

/// Rasterize one 2D textured triangle `(x0,y0,u0,v0) .. (x2,y2,u2,v2)` in pixel space.
#[allow(clippy::too_many_arguments)]
unsafe fn rasterize_textured_tri(
    root: u64,
    depth: u32,
    target: &TexInfo,
    src_tex: &TexInfo,
    sc_x0: usize,
    sc_y0: usize,
    sc_x1: usize,
    sc_y1: usize,
    x0: f32,
    y0: f32,
    u0: f32,
    v0: f32,
    x1: f32,
    y1: f32,
    u1: f32,
    v1: f32,
    x2: f32,
    y2: f32,
    u2: f32,
    v2: f32,
    tint: [f32; 4],
    blend: bool,
) {
    let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if area.abs() < 1e-4 || target.bpp() == 0 || src_tex.bpp() == 0 || src_tex.width == 0 || src_tex.height == 0 {
        return;
    }
    record(Path::Software);
    let inv_area = 1.0 / area;
    let min_x = x0.min(x1).min(x2).max(0.0) as usize;
    let min_y = y0.min(y1).min(y2).max(0.0) as usize;
    let max_x = ((x0.max(x1).max(x2) + 0.5).max(0.0) as usize).min(target.width);
    let max_y = ((y0.max(y1).max(y2) + 0.5).max(0.0) as usize).min(target.height);
    let bx0 = min_x.max(sc_x0);
    let by0 = min_y.max(sc_y0);
    let bx1 = max_x.min(sc_x1);
    let by1 = max_y.min(sc_y1);
    if bx1 <= bx0 || by1 <= by0 {
        return;
    }
    let mut src_cache = PageCache::new();
    let mut dst_cache = PageCache::new();
    let src_bpp = src_tex.bpp();
    let [rm, gm, bm, am] = tint.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32);
    for py in by0..by1 {
        let fy = py as f32 + 0.5;
        for px in bx0..bx1 {
            let fx = px as f32 + 0.5;
            let w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_area;
            let w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                let su = u0 * w0 + u1 * w1 + u2 * w2;
                let sv = v0 * w0 + v1 * w1 + v2 * w2;
                let sx = (su.max(0.0) as usize).min(src_tex.width - 1);
                let sy = (sv.max(0.0) as usize).min(src_tex.height - 1);
                if let Some(spa) = unsafe { src_cache.resolve_addr(root, depth, src_tex, sy * src_tex.bpr + sx * src_bpp) } {
                    let (mut sb, mut sg, mut sr, mut sa) = unsafe { read_texel(spa, src_tex) };
                    let mul = |v: u8, k: u32| ((v as u32 * k + 127) / 255) as u8;
                    (sb, sg, sr, sa) = (mul(sb, bm), mul(sg, gm), mul(sr, rm), mul(sa, am));
                    unsafe {
                        write_pixel_cached(root, depth, target, &mut dst_cache, px, py, sb, sg, sr, sa, blend);
                    }
                }
            }
        }
    }
}

/// Rasterize one 2D solid-color triangle.
#[allow(clippy::too_many_arguments)]
unsafe fn rasterize_solid_tri(
    root: u64,
    depth: u32,
    target: &TexInfo,
    sc_x0: usize,
    sc_y0: usize,
    sc_x1: usize,
    sc_y1: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    b: u8,
    g: u8,
    r: u8,
    a: u8,
    blend: bool,
) {
    let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if area.abs() < 1e-4 {
        return;
    }
    record(Path::Software);
    let inv_area = 1.0 / area;
    let bx0 = (x0.min(x1).min(x2).max(0.0) as usize).max(sc_x0);
    let by0 = (y0.min(y1).min(y2).max(0.0) as usize).max(sc_y0);
    let bx1 = ((x0.max(x1).max(x2) + 0.5).max(0.0) as usize).min(target.width).min(sc_x1);
    let by1 = ((y0.max(y1).max(y2) + 0.5).max(0.0) as usize).min(target.height).min(sc_y1);
    if bx1 <= bx0 || by1 <= by0 {
        return;
    }
    let mut dst_cache = PageCache::new();
    for py in by0..by1 {
        let fy = py as f32 + 0.5;
        for px in bx0..bx1 {
            let fx = px as f32 + 0.5;
            let w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_area;
            let w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                unsafe { write_pixel_cached(root, depth, target, &mut dst_cache, px, py, b, g, r, a, blend) };
            }
        }
    }
}

/// Emit a quad clipped to scissor rect with proportional UV clipping.
#[allow(clippy::too_many_arguments)]
unsafe fn emit_clipped_textured_quad(
    root: u64,
    depth: u32,
    target: &TexInfo,
    src_tex: &TexInfo,
    sc_x0: usize,
    sc_y0: usize,
    sc_x1: usize,
    sc_y1: usize,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    min_u: f32,
    min_v: f32,
    max_u: f32,
    max_v: f32,
    tint: [f32;4],
    blend: bool,
) {
    if max_x <= min_x || max_y <= min_y {
        return;
    }
    let sc_x0 = sc_x0.min(target.width);
    let sc_y0 = sc_y0.min(target.height);
    let sc_x1 = sc_x1.min(target.width);
    let sc_y1 = sc_y1.min(target.height);
    let x0 = (min_x.max(0.0) as usize).max(sc_x0);
    let y0 = (min_y.max(0.0) as usize).max(sc_y0);
    let x1 = ((max_x + 0.5).max(0.0) as usize).min(sc_x1);
    let y1 = ((max_y + 0.5).max(0.0) as usize).min(sc_y1);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let normalized = min_u.max(max_u) <= 1.05
        && min_v.max(max_v) <= 1.05
        && min_u.min(max_u) >= -0.05
        && min_v.min(max_v) >= -0.05;
    let (su0, sv0, su1, sv1) = if normalized {
        (
            min_u * src_tex.width as f32,
            min_v * src_tex.height as f32,
            max_u * src_tex.width as f32,
            max_v * src_tex.height as f32,
        )
    } else {
        (min_u, min_v, max_u, max_v)
    };
    let qw = (max_x - min_x).max(1e-6);
    let qh = (max_y - min_y).max(1e-6);
    let tx0 = ((x0 as f32) - min_x).clamp(0.0, qw) / qw;
    let ty0 = ((y0 as f32) - min_y).clamp(0.0, qh) / qh;
    let tx1 = ((x1 as f32) - min_x).clamp(0.0, qw) / qw;
    let ty1 = ((y1 as f32) - min_y).clamp(0.0, qh) / qh;
    unsafe {
        blit_textured_rect(
            root,
            depth,
            target,
            src_tex,
            x0,
            y0,
            x1,
            y1,
            su0 + (su1 - su0) * tx0,
            sv0 + (sv1 - sv0) * ty0,
            su0 + (su1 - su0) * tx1,
            sv0 + (sv1 - sv0) * ty1,
            tint,
            blend,
        );
    }
}

/// Unified draw execution for `drawPrimitives` (`op=0x0..0x3`) and `drawIndexedPrimitives` (`op=0x6..0x9`).
#[allow(clippy::too_many_arguments)]
unsafe fn exec_draw(
    sw: &mut SwState,
    root: u64,
    depth: u32,
    res_table: u64,
    desc_pt: u64,
    target: &TexInfo,
    sc_x0: usize,
    sc_y0: usize,
    sc_x1: usize,
    sc_y1: usize,
    pso_id: u32,
    prim: u32,
    vstart: usize,
    count: usize,
    inst_cnt: usize,
    indexed: Option<(u32, u64, u32)>,
    frag_tex: &[u32; 32],
    frag_tex_fresh_mask: u32,
    vert_buf: &[(u32, u64); 32],
    frag_buf: &[(u32, u64); 32],
) {
    if inst_cnt == 0 {
        return;
    }
    let _ = &sw.instanced_log_count;
    if inst_cnt > 1 && prim == 4 && count == 4 && target.width > 0 && target.height > 0 {
        // Terminal.app instanced glyph quads:
        //   vb1: 6 floats/instance = (dst_x, dst_y_top_bottomup, glyph_w, glyph_h, atlas_byte_off, atlas_row_stride)
        //   frag_buf[9]: linear A8/R8 glyph alpha bitmap buffer
        if frag_buf[9].0 != 0 && vert_buf[1].0 != 0 {
            if let (Some((atlas_gva, atlas_len)), Some((b1, _))) = (
                unsafe { resolve_buffer(root, depth, res_table, frag_buf[9].0) },
                unsafe { resolve_buffer(root, depth, res_table, vert_buf[1].0) },
            ) {
                record(Path::Software);
                let n = inst_cnt.min(4096);
                let th_f = target.height as f32;
                let vb_base = b1.wrapping_add(vert_buf[1].1);
                let atlas_base = atlas_gva.wrapping_add(frag_buf[9].1);
                let sc_x1_c = sc_x1.min(target.width);
                let sc_y1_c = sc_y1.min(target.height);
                let mut dst_cache = PageCache::new();
                for i in 0..n {
                    let p = vb_base + (i as u64) * 24;
                    let dx = unsafe { read_gpu_f32(root, depth, p) };
                    let dy = unsafe { read_gpu_f32(root, depth, p + 4) };
                    let gw = unsafe { read_gpu_f32(root, depth, p + 8) };
                    let gh = unsafe { read_gpu_f32(root, depth, p + 12) };
                    let boff = unsafe { read_gpu_f32(root, depth, p + 16) };
                    let bstr = unsafe { read_gpu_f32(root, depth, p + 20) };
                    if !(dx.is_finite() && dy.is_finite() && gw >= 1.0 && gh >= 1.0
                        && gw <= 128.0 && gh <= 128.0 && boff.is_finite() && boff >= 0.0
                        && bstr.is_finite() && bstr >= 1.0 && bstr <= 256.0)
                    {
                        continue;
                    }
                    let x0 = (dx + 0.5) as isize;
                    let y0 = (th_f - dy + 0.5) as isize;
                    let w = (gw + 0.5) as usize;
                    let h = (gh + 0.5) as usize;
                    let stride = (bstr + 0.5) as usize;
                    let off = (boff + 0.5) as u64;
                    if atlas_len > 0 && off.saturating_add((h * stride) as u64) > atlas_len {
                        continue;
                    }
                    for gy in 0..h {
                        let py = y0 + gy as isize;
                        if py < sc_y0 as isize || py >= sc_y1_c as isize {
                            continue;
                        }
                        let row_off = off + (gy * stride) as u64;
                        for gx in 0..w {
                            let px = x0 + gx as isize;
                            if px < sc_x0 as isize || px >= sc_x1_c as isize {
                                continue;
                            }
                            let a = unsafe { read_gpu_u8(root, depth, atlas_base + row_off + gx as u64) };
                            if a > 0 {
                                let c = mul_div_255(0xe6, a as u32) as u8;
                                unsafe {
                                    write_pixel_cached(
                                        root, depth, target, &mut dst_cache,
                                        px as usize, py as usize,
                                        c, c, c, a, true,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    sw.draw_log_count += 1;
    let is_idx = indexed.is_some();
    if is_idx {
        sw.idx_draw_log_count += 1;
    }
    static PIPELINE_DRAWS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    PIPELINE_DRAWS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let is_new_pso = record_new_pso(sw, pso_id);
    if is_new_pso {
        if let Some((gva, size)) = unsafe { resolve_buffer(root, depth, res_table, pso_id) } {
            unsafe { on_resource_create(root, depth, gva, size as usize) };
        }
    }
    let (disp_w, disp_h, _) = crate::fb::preferred_guest_mode();
    let is_screen = target.width == disp_w as usize && target.height == disp_h as usize;
    let is_offscreen = target.width > 0 && !is_screen;
    let log_offscreen = is_offscreen && sw.offscreen_log_count < 12;
    if log_offscreen {
        sw.offscreen_log_count += 1;
    }
    let log_idx = is_idx && sw.idx_draw_log_count <= 8;
    // Dedicated menu-bar draw logger: catches both `dst=Wx24`/`44x24` AND
    // screen draws that sample any `height==24` menu-bar texture!
    let mut samples_menu_tex = false;
    if is_screen && sw.menu_log_count < 24 {
        for s in 0..=3 {
            if frag_tex[s] != 0 {
                if let Some(ti) = unsafe { resolve_texture(root, depth, res_table, desc_pt, frag_tex[s]) } {
                    if ti.height == 24 && ti.width >= 32 {
                        samples_menu_tex = true;
                        break;
                    }
                }
            }
        }
    }
    let is_menu_bar = (target.height > 0 && target.height <= 32 && target.width >= 32)
        || samples_menu_tex;
    let log_menu = is_menu_bar && sw.menu_log_count < 24;
    if log_menu {
        sw.menu_log_count += 1;
    }
    if sw.draw_log_count <= 4 || is_new_pso || log_offscreen || log_idx || log_menu {
        let mut com = SerialPort;
        let tag = if is_idx { "DRAW_IDX" } else { "DRAW" };
        let _ = write!(
            com,
            "[metal-sw] {}#{} dst={}x{} pso=0x{:x} prim={} cnt={} st={} vb=({:x}+{:x},{:x}+{:x},{:x}+{:x},{:x}+{:x}) fb=({:x}+{:x},{:x}+{:x},{:x}+{:x}) ftex=[",
            tag,
            sw.draw_log_count,
            target.width,
            target.height,
            pso_id,
            prim,
            count,
            vstart,
            vert_buf[0].0,
            vert_buf[0].1,
            vert_buf[1].0,
            vert_buf[1].1,
            vert_buf[2].0,
            vert_buf[2].1,
            vert_buf[3].0,
            vert_buf[3].1,
            frag_buf[0].0,
            frag_buf[0].1,
            frag_buf[1].0,
            frag_buf[1].1,
            frag_buf[2].0,
            frag_buf[2].1,
        );
        for s in 0..32 {
            if frag_tex[s] != 0 {
                let tid = frag_tex[s];
                let ev = res_table.wrapping_add((tid as u64) * 12);
                let rt = unsafe { read_gpu_u32(root, depth, ev) } & 0xff;
                if let Some(ti) = unsafe { resolve_texture(root, depth, res_table, desc_pt, tid) } {
                    let mut p0 = 0u32;
                    let mut pc = PageCache::new();
                    let bpp = ti.bpp();
                    if let Some(pa) = unsafe { pc.resolve_addr(root, depth, &ti, (ti.height / 2) * ti.bpr + (ti.width / 2) * bpp) } {
                        p0 = if bpp == 1 {
                            unsafe { *(pa as *const u8) as u32 }
                        } else if bpp == 2 {
                            unsafe { (*(pa as *const u8) as u32) | ((*((pa + 1) as *const u8) as u32) << 8) }
                        } else {
                            unsafe { *(pa as *const u32) }
                        };
                    }
                    let _ = write!(com, "{}:0x{:x}(t{},{}x{},b{},p{},c={:08x}),", s, tid, rt, ti.width, ti.height, ti.bpr, bpp, p0);
                } else {
                    let _ = write!(com, "{}:0x{:x}(t{},NONE),", s, tid, rt);
                }
            }
        }
        let _ = write!(com, "]");
        if let Some((ib_id, ib_off, ib_ty)) = indexed {
            if let Some((ib_gva, _)) = unsafe { resolve_buffer(root, depth, res_table, ib_id) } {
                let _ = write!(com, " ib=({:x}+{:x},t{})[", ib_id, ib_off, ib_ty);
                let n = count.min(12);
                for k in 0..n {
                    let iv = if ib_ty == 0 {
                        let w = unsafe { read_gpu_u32(root, depth, ib_gva + ib_off + ((k & !1) as u64) * 2) };
                        if (k & 1) == 0 { w & 0xffff } else { w >> 16 }
                    } else {
                        unsafe { read_gpu_u32(root, depth, ib_gva + ib_off + (k as u64) * 4) }
                    };
                    let _ = write!(com, "{},", iv);
                }
                let _ = write!(com, "]");
            }
            if let Some((b1, _)) = unsafe { resolve_buffer(root, depth, res_table, vert_buf[1].0) } {
                let _ = write!(com, " sc=({},{},{},{}) v1=", sc_x0, sc_y0, sc_x1, sc_y1);
                for k in 0..24u64 {
                    let f = unsafe { read_gpu_f32(root, depth, b1 + vert_buf[1].1 + k * 4) };
                    let _ = write!(com, "{:.2},", f);
                }
            }
            if vert_buf[0].0 != 0 {
                if let Some((b0_u, _)) = unsafe { resolve_buffer(root, depth, res_table, vert_buf[0].0) } {
                    let _ = write!(com, " vb0m=");
                    for k in 0..16u64 {
                        let f = unsafe { read_gpu_f32(root, depth, b0_u + vert_buf[0].1 + k * 4) };
                        let _ = write!(com, "{:.4},", f);
                    }
                }
            }
        } else if let Some((b0, _)) = unsafe { resolve_buffer(root, depth, res_table, vert_buf[0].0) } {
            let _ = write!(com, " v0=");
            for k in 0..16u64 {
                let f = unsafe { read_gpu_f32(root, depth, b0 + vert_buf[0].1 + k * 4) };
                let _ = write!(com, "{:.2},", f);
            }
        }
        let _ = writeln!(com);
    }

    if target.width == 0 || target.bpp() == 0 || count < 3 {
        return;
    }

    // On-the-fly vertex index accessors (supports arbitrarily large glyph/UI batches without a 768-index cap)
    let mut use_vb1_48 = false;
    let ib_info = if let Some((ib_id, ib_off, ib_ty)) = indexed {
        let Some((ib_gva, _)) = (unsafe { resolve_buffer(root, depth, res_table, ib_id) }) else {
            return;
        };
        if vert_buf[1].0 != 0 && (vert_buf[1].0 == ib_id || vert_buf[0].0 == 0) {
            use_vb1_48 = true;
        }
        Some((ib_gva, ib_off, ib_ty))
    } else {
        None
    };

    let (vb_slot_id, vb_slot_off) = if use_vb1_48 { vert_buf[1] } else { vert_buf[0] };
    let Some((b0, _)) = (unsafe { resolve_buffer(root, depth, res_table, vb_slot_id) }) else {
        return;
    };
    let vb_base = b0 + vb_slot_off;

    let read_raw_idx = |k: usize| -> u32 {
        if let Some((ib_gva, ib_off, ib_ty)) = ib_info {
            if ib_ty == 0 {
                let addr = ib_gva + ib_off + (k as u64) * 2;
                let aligned = addr & !3;
                let w = unsafe { read_gpu_u32(root, depth, aligned) };
                if (addr & 2) == 0 { w & 0xffff } else { w >> 16 }
            } else {
                unsafe { read_gpu_u32(root, depth, ib_gva + ib_off + (k as u64) * 4) }
            }
        } else {
            (vstart + k) as u32
        }
    };
    let tri_count = if prim == 4 {
        count.saturating_sub(2).min(16384)
    } else {
        (count / 3).min(16384)
    };
    let tri_vert = |t: usize, corner: usize| -> u32 {
        if prim == 4 {
            read_raw_idx(t + corner)
        } else {
            read_raw_idx(t * 3 + corner)
        }
    };
    if tri_count == 0 {
        return;
    }

    // Resolve active fragment texture: CoreAnimation (`use_vb1_48`) ALWAYS binds its primary
    // layer texture in slot 3. Never fall back to slot 0..2 when `use_vb1_48` is active, because
    // slot 0 frequently retains a stale texture from an earlier non-indexed draw in the same
    // encoder (e.g. a 249x249 drop-shadow or 64x64 rainbow beachball cursor, which would
    // otherwise clobber `1x1` + slot 9 `NSVisualEffectView` vibrancy backdrops in Language Chooser & menu bar!).
    let mut active_tex: Option<TexInfo> = None;
    let mut vibrancy_backdrop = false;
    if use_vb1_48 {
        if frag_tex[3] != 0 {
            active_tex = unsafe { resolve_texture(root, depth, res_table, desc_pt, frag_tex[3]) };
        }
        if (frag_tex_fresh_mask & (1 << 9)) != 0
            && frag_tex[9] != 0
            && active_tex.is_none_or(|t| t.width <= 1 && t.height <= 1)
        {
            active_tex = None;
            vibrancy_backdrop = true;
        }
    } else {
        for pass in [true, false] {
            if active_tex.is_some() {
                break;
            }
            for s in [0usize, 1, 2, 3] {
                if pass && (frag_tex_fresh_mask & (1 << s)) == 0 {
                    continue;
                }
                if frag_tex[s] != 0 {
                    if let Some(t) = unsafe { resolve_texture(root, depth, res_table, desc_pt, frag_tex[s]) } {
                        if t.width > 1 || t.height > 1 {
                            active_tex = Some(t);
                            break;
                        } else if active_tex.is_none() {
                            active_tex = Some(t);
                        }
                    }
                }
            }
        }
        if let Some(t) = active_tex {
            if t.width == 1 && t.height == 1 && (frag_tex_fresh_mask & (1 << 9)) != 0 && frag_tex[9] != 0 {
                // CoreAnimation dark-mode vibrancy backdrop pass (1x1 dummy + slot 9 color-cube LUT)
                active_tex = None;
                vibrancy_backdrop = true;
            }
        }
    }

    if use_vb1_48 {
        // CoreAnimation / SkyLight indexed 48-byte (12-float) vertex path in `vb1`.
        // Auto-detect (x, y) float-pair offset and optional (u, v) pair across first 4 vertices.
        let mut pos_off: usize = 0;
        let mut pos_ndc = false;
        let mut found_pos = false;
        let mut uv_off: Option<usize> = None;
        let tw_f = target.width as f32;
        let th_f = target.height as f32;
        let v0_i = tri_vert(0, 0);
        let v1_i = tri_vert(0, 1);
        let v2_i = tri_vert(0, 2);
        let mut v3_i = v2_i;
        if tri_count >= 2 {
            for c in 0..3 {
                let cand_v = tri_vert(1, c);
                if cand_v != v0_i && cand_v != v1_i && cand_v != v2_i {
                    v3_i = cand_v;
                    break;
                }
            }
        }
        let mut unit_quad = false;
        let probe_verts = [v0_i, v1_i, v2_i, v3_i];
        for cand in [0usize, 2, 4, 6, 8, 10] {
            let mut min_x = f32::MAX;
            let mut max_x = f32::MIN;
            let mut min_y = f32::MAX;
            let mut max_y = f32::MIN;
            let mut ok = true;
            for &vi in &probe_verts {
                let p = vb_base + (vi as u64) * 48 + (cand as u64) * 4;
                let x = unsafe { read_gpu_f32(root, depth, p) };
                let y = unsafe { read_gpu_f32(root, depth, p + 4) };
                if !x.is_finite() || !y.is_finite() || x.abs() > 8192.0 || y.abs() > 8192.0 {
                    ok = false;
                    break;
                }
                if x < min_x { min_x = x; }
                if x > max_x { max_x = x; }
                if y < min_y { min_y = y; }
                if y > max_y { max_y = y; }
            }
            if ok {
                if !found_pos && (max_x - min_x) > 1e-3 && (max_y - min_y) > 1e-3 {
                    pos_off = cand;
                    let in_ndc_box = min_x >= -1.05
                        && max_x <= 1.05
                        && min_y >= -1.05
                        && max_y <= 1.05
                        && (max_x - min_x) <= 2.1
                        && (max_y - min_y) <= 2.1;
                    // Unit-square [0..1, 0..1] quads (used by CoreAnimation solid/selection
                    // CALayers with a per-layer affine MVP) are NOT raw Metal NDC [-1..+1]:
                    // treating [0..1] as NDC paints a giant box over the upper-right quadrant.
                    let is_unit_quad =
                        in_ndc_box && min_x >= -0.05 && min_y >= -0.05;
                    pos_ndc = in_ndc_box && !is_unit_quad;
                    found_pos = true;
                    if is_unit_quad {
                        // Mark via sentinel so the MVP scanner uses unit-quad scale bounds
                        // and skips the draw if no affine MVP is found.
                        unit_quad = true;
                    }
                } else if found_pos && uv_off.is_none() && ((max_x - min_x) > 1e-3 || (max_y - min_y) > 1e-3) {
                    uv_off = Some(cand);
                    break;
                }
            }
        }
        if !found_pos {
            return;
        }
        // Scan bound uniform buffers (`vb0`, `vb2`, `vb3`, `fb1`, `fb2`) at 4-byte steps up to +0x100
        // for a 4x4 orthographic/affine MVP matrix mapping CoreAnimation window-local vertices into Metal NDC.
        let mut mvp: Option<(f32, f32, f32, f32, f32, f32)> = None; // (ax, bx, tx, ay, by, ty)
        if !pos_ndc {
            let (sx_lo, sx_hi, sy_lo, sy_hi) = if unit_quad {
                (0.002f32, 2.5f32, 0.002f32, 2.5f32)
            } else {
                (0.45 / tw_f, 4.5 / tw_f, 0.45 / th_f, 4.5 / th_f)
            };
            let cands: [(u8, u32, u64); 6] = [
                (2, vert_buf[2].0, vert_buf[2].1),
                (0, vert_buf[0].0, vert_buf[0].1),
                (3, vert_buf[3].0, vert_buf[3].1),
                (4, vert_buf[4].0, vert_buf[4].1),
                (11, frag_buf[1].0, frag_buf[1].1),
                (12, frag_buf[2].0, frag_buf[2].1),
            ];
            'mvp_search: for &(tag, bid, boff) in &cands {
                if bid == 0 {
                    continue;
                }
                let Some((bgva, _)) = (unsafe { resolve_buffer(root, depth, res_table, bid) }) else {
                    continue;
                };
                let base_u = bgva.wrapping_add(boff);
                // Read 80 floats (320 bytes) once and scan sliding 16-float windows
                let mut fbuf = [0.0f32; 80];
                for k in 0..80 {
                    fbuf[k] = unsafe { read_gpu_f32(root, depth, base_u + (k as u64) * 4) };
                }
                for st_i in 0..=64 {
                    let m = &fbuf[st_i..st_i + 16];
                    if !m[0].is_finite() || !m[5].is_finite() || !m[15].is_finite() {
                        continue;
                    }
                    if m[0].abs() < sx_lo || m[0].abs() > sx_hi || m[5].abs() < sy_lo || m[5].abs() > sy_hi {
                        continue;
                    }
                    if m[1].abs() > 1e-3
                        || m[2].abs() > 1e-3
                        || m[4].abs() > 1e-3
                        || m[6].abs() > 1e-3
                        || m[8].abs() > 1e-3
                        || m[9].abs() > 1e-3
                        || !m[10].is_finite()
                        || m[10].abs() > 2.0
                        || (m[15] - 1.0).abs() > 0.05
                    {
                        continue;
                    }
                    let col_major = m[3].abs() <= 1e-3
                        && m[7].abs() <= 1e-3
                        && m[11].abs() <= 1e-3
                        && m[12].is_finite()
                        && m[13].is_finite()
                        && m[12].abs() <= 4.0
                        && m[13].abs() <= 4.0;
                    let row_major = m[12].abs() <= 1e-3
                        && m[13].abs() <= 1e-3
                        && m[14].abs() <= 1e-3
                        && m[3].is_finite()
                        && m[7].is_finite()
                        && m[3].abs() <= 4.0
                        && m[7].abs() <= 4.0;
                    if col_major {
                        mvp = Some((m[0], m[4], m[12], m[1], m[5], m[13]));
                    } else if row_major {
                        mvp = Some((m[0], m[1], m[3], m[4], m[5], m[7]));
                    }
                    if let Some((ax, _, tx, _, by, ty)) = mvp {
                        if sw.mvp_log_count < 10 || (target.height == 24 && sw.mvp_log_count < 14) {
                            sw.mvp_log_count += 1;
                            let _ = writeln!(
                                SerialPort,
                                "[metal-sw] MVP-HIT dst={}x{} slot={} buf=0x{:x}+0x{:x} +0x{:x} ax={:.5} by={:.5} tx={:.4} ty={:.4}",
                                target.width, target.height, tag, bid, boff, st_i * 4, ax, by, tx, ty
                            );
                        }
                        break 'mvp_search;
                    }
                }
            }
        }
        if unit_quad && mvp.is_none() {
            return;
        }
        let read_v48 = |idx: u32| -> (f32, f32, f32, f32) {
            let p = vb_base + (idx as u64) * 48;
            let raw_x = unsafe { read_gpu_f32(root, depth, p + (pos_off as u64) * 4) };
            let raw_y = unsafe { read_gpu_f32(root, depth, p + (pos_off as u64) * 4 + 4) };
            let (x, y) = if let Some((ax, bx, tx, ay, by, ty)) = mvp {
                let ndc_x = raw_x * ax + raw_y * bx + tx;
                let ndc_y = raw_x * ay + raw_y * by + ty;
                ((ndc_x * 0.5 + 0.5) * tw_f, (0.5 - ndc_y * 0.5) * th_f)
            } else if pos_ndc {
                ((raw_x * 0.5 + 0.5) * tw_f, (0.5 - raw_y * 0.5) * th_f)
            } else {
                // CoreAnimation / Quartz uses bottom-up Y (y=0 at bottom, y=H at top)
                (raw_x, th_f - raw_y)
            };
            let (u, v) = if let Some(uo) = uv_off {
                (
                    unsafe { read_gpu_f32(root, depth, p + (uo as u64) * 4) },
                    unsafe { read_gpu_f32(root, depth, p + (uo as u64) * 4 + 4) },
                )
            } else {
                (0.0, 0.0)
            };
            (x, y, u, v)
        };
        if let Some(src_tex) = active_tex {
            // Skip CoreAnimation rounded-corner border/mask passes (A8/RG8 9-slice corner masks
            // such as 27x27 on windows and 14x14 + slot-4 backdrop on dropdown menus) so they
            // don't paint opaque white/gray corner triangles without the shader cutout.
            if is_corner_mask_tex(&src_tex, frag_tex[4] != 0) {
                return;
            }
            // Always allow premultiplied blending for non-opaque pixels (write_pixel_cached
            // already skips RMW for sa==255 and early-returns for sa==0), so full-screen
            // same-size transparent overlays never paint black over the desktop.
            let alpha_blend = true;
            let is_screen_shadow_a8 =
                is_screen && src_tex.is_a8() && src_tex.width >= 64 && src_tex.height >= 64;
            let vb1_tint_for = |verts: &[u32]| -> [f32; 4] {
                if is_screen_shadow_a8 {
                    return [0.0, 0.0, 0.0, 0.5];
                }
                if pos_off == 0 && uv_off != Some(4) {
                    let color = |idx: u32| {
                        let p = vb_base + idx as u64 * 48 + 16;
                        [0, 4, 8, 12].map(|off| unsafe { read_gpu_f32(root, depth, p + off) })
                    };
                    let c = color(verts[0]);
                    if c[3] > 0.0
                        && c[3] <= 1.0
                        && c[..3].iter().all(|v| (0.0..=c[3] + 1e-3).contains(v))
                        && verts.iter().all(|&idx| color(idx) == c)
                    {
                        return c;
                    }
                }
                [1.0; 4]
            };
            let mut t = 0usize;
            while t < tri_count {
                let (i0, i1, i2) = (tri_vert(t, 0), tri_vert(t, 1), tri_vert(t, 2));
                let (x0, y0, u0, v0) = read_v48(i0);
                let (x1, y1, u1, v1) = read_v48(i1);
                let (x2, y2, u2, v2) = read_v48(i2);
                if t + 1 < tri_count {
                    let (j0, j1, j2) = (tri_vert(t + 1, 0), tri_vert(t + 1, 1), tri_vert(t + 1, 2));
                    let (ax0, ay0, au0, av0) = read_v48(j0);
                    let (ax1, ay1, au1, av1) = read_v48(j1);
                    let (ax2, ay2, au2, av2) = read_v48(j2);
                    let xs = [x0, x1, x2, ax0, ax1, ax2];
                    let ys = [y0, y1, y2, ay0, ay1, ay2];
                    let min_x = xs.iter().copied().fold(f32::MAX, f32::min);
                    let max_x = xs.iter().copied().fold(f32::MIN, f32::max);
                    let min_y = ys.iter().copied().fold(f32::MAX, f32::min);
                    let max_y = ys.iter().copied().fold(f32::MIN, f32::max);
                    let area1 = ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)).abs();
                    let area2 = ((ax1 - ax0) * (ay2 - ay0) - (ay1 - ay0) * (ax2 - ax0)).abs();
                    if is_complementary_quad(&xs, &ys, min_x, max_x, min_y, max_y, area1, area2) {
                        let quad_uv = if uv_off.is_some() {
                            let us = [u0, u1, u2, au0, au1, au2];
                            let vs = [v0, v1, v2, av0, av1, av2];
                            axis_aligned_quad_uv(&xs, &ys, &us, &vs, min_x, max_x, min_y, max_y)
                        } else {
                            Some((0.0, 0.0, 1.0, 1.0))
                        };
                        if let Some((u_min_x, v_min_y, u_max_x, v_max_y)) = quad_uv {
                            let tint = vb1_tint_for(&[i0, i1, i2, j0, j1, j2]);
                            if is_stretched_vibrancy_blur(
                                is_screen,
                                target.width,
                                target.height,
                                &src_tex,
                                max_x - min_x,
                                max_y - min_y,
                                u_max_x - u_min_x,
                                v_max_y - v_min_y,
                            ) {
                                // Menu-bar vibrancy strips use #1a1a1a; window titlebar strips use #282828.
                                // Overwrite (`blend=false`) so stale cursor pixels and previous resized title text are cleared.
                                if max_y - min_y <= 32.0 {
                                    let rx0 = (min_x.max(0.0) as usize).max(sc_x0);
                                    let ry0 = (min_y.max(0.0) as usize).max(sc_y0);
                                    let rx1 = ((max_x + 0.5).max(0.0) as usize).min(sc_x1);
                                    let ry1 = ((max_y + 0.5).max(0.0) as usize).min(sc_y1);
                                    let c = if is_screen && max_y <= 24.5 { 0x1a } else { 0x28 };
                                    unsafe {
                                        fill_solid_rect(root, depth, target, rx0, ry0, rx1, ry1, c, c, c, 0xff, false);
                                    }
                                }
                                t += 2;
                                continue;
                            }
                            unsafe {
                                emit_clipped_textured_quad(
                                    root, depth, target, &src_tex,
                                    sc_x0, sc_y0, sc_x1, sc_y1,
                                    min_x, min_y, max_x, max_y,
                                    u_min_x, v_min_y, u_max_x, v_max_y,
                                    tint, alpha_blend || tint[3] < 1.,
                                );
                            }
                            t += 2;
                            continue;
                        }
                    }
                }
                if uv_off.is_some() {
                    let normalized = u0.max(u1).max(u2) <= 1.05
                        && v0.max(v1).max(v2) <= 1.05
                        && u0.min(u1).min(u2) >= -0.05
                        && v0.min(v1).min(v2) >= -0.05;
                    let (su0, sv0, su1, sv1, su2, sv2) = if normalized {
                        let sw_f = src_tex.width as f32;
                        let sh_f = src_tex.height as f32;
                        (u0 * sw_f, v0 * sh_f, u1 * sw_f, v1 * sh_f, u2 * sw_f, v2 * sh_f)
                    } else {
                        (u0, v0, u1, v1, u2, v2)
                    };
                    let tint = vb1_tint_for(&[i0, i1, i2]);
                    unsafe {
                        rasterize_textured_tri(
                            root, depth, target, &src_tex,
                            sc_x0, sc_y0, sc_x1, sc_y1,
                            x0, y0, su0, sv0, x1, y1, su1, sv1, x2, y2, su2, sv2,
                            tint, alpha_blend || tint[3] < 1.,
                        );
                    }
                }
                t += 1;
            }
        } else if vibrancy_backdrop {
            // CoreAnimation vibrancy backdrop overwrites the target region with transformed dark-mode backdrop
            // (must NOT alpha-blend onto stale frontbuffer cursor pixels!).
            let mut t = 0usize;
            while t < tri_count {
                let (x0, y0, _, _) = read_v48(tri_vert(t, 0));
                let (x1, y1, _, _) = read_v48(tri_vert(t, 1));
                let (x2, y2, _, _) = read_v48(tri_vert(t, 2));
                if t + 1 < tri_count {
                    let (ax0, ay0, _, _) = read_v48(tri_vert(t + 1, 0));
                    let (ax1, ay1, _, _) = read_v48(tri_vert(t + 1, 1));
                    let (ax2, ay2, _, _) = read_v48(tri_vert(t + 1, 2));
                    let xs = [x0, x1, x2, ax0, ax1, ax2];
                    let ys = [y0, y1, y2, ay0, ay1, ay2];
                    let min_x = xs.iter().copied().fold(f32::MAX, f32::min);
                    let max_x = xs.iter().copied().fold(f32::MIN, f32::max);
                    let min_y = ys.iter().copied().fold(f32::MAX, f32::min);
                    let max_y = ys.iter().copied().fold(f32::MIN, f32::max);
                    let area1 = ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)).abs();
                    let area2 = ((ax1 - ax0) * (ay2 - ay0) - (ay1 - ay0) * (ax2 - ax0)).abs();
                    if is_complementary_quad(&xs, &ys, min_x, max_x, min_y, max_y, area1, area2) {
                        let rx0 = (min_x.max(0.0) as usize).max(sc_x0);
                        let ry0 = (min_y.max(0.0) as usize).max(sc_y0);
                        let rx1 = ((max_x + 0.5).max(0.0) as usize).min(sc_x1);
                        let ry1 = ((max_y + 0.5).max(0.0) as usize).min(sc_y1);
                        unsafe {
                            fill_solid_rect(root, depth, target, rx0, ry0, rx1, ry1, 0x28, 0x28, 0x28, 0xff, false);
                        }
                        t += 2;
                        continue;
                    }
                }
                unsafe {
                    rasterize_solid_tri(
                        root, depth, target,
                        sc_x0, sc_y0, sc_x1, sc_y1,
                        x0, y0, x1, y1, x2, y2,
                        0x28, 0x28, 0x28, 0xff, false,
                    );
                }
                t += 1;
            }
        } else if pos_off == 0
            && (0..16).all(|s| (frag_tex_fresh_mask & (1 << s)) == 0 || frag_tex[s] == 0)
        {
            // CoreAnimation / Terminal.app untextured solid-color indexed CALayer:
            //   - CoreAnimation stores premultiplied f32 RGBA at `vb1 + 16`.
            //   - Terminal.app (`pso=0xd` background & cursor) stores f16 `half4` RGBA at `vb1 + 32`.
            let read_c = |idx: u32| -> [f32; 4] {
                let p = vb_base + (idx as u64) * 48 + 16;
                [0, 4, 8, 12].map(|off| unsafe { read_gpu_f32(root, depth, p + off) })
            };
            let read_c_half4 = |idx: u32| -> Option<[u16; 4]> {
                let p = vb_base + (idx as u64) * 48 + 32;
                let w0 = unsafe { read_gpu_u32(root, depth, p) };
                let w1 = unsafe { read_gpu_u32(root, depth, p + 4) };
                let h = [
                    (w0 & 0xffff) as u16,
                    (w0 >> 16) as u16,
                    (w1 & 0xffff) as u16,
                    (w1 >> 16) as u16,
                ];
                if h.iter().all(|&v| (v & 0x8000) == 0 && (v & 0x7fff) <= 0x3c00) && f16_to_u8(h[3]) > 0 {
                    Some(h)
                } else {
                    None
                }
            };
            let mut t = 0usize;
            while t < tri_count {
                let i0 = tri_vert(t, 0);
                let i1 = tri_vert(t, 1);
                let i2 = tri_vert(t, 2);
                let mut c = read_c(i0);
                let mut valid_c = c.iter().all(|v| v.is_finite())
                    && (0.0..=1.0).contains(&c[3])
                    && c[..3].iter().all(|v| (0.0..=c[3] + 1e-3).contains(v))
                    && read_c(i1) == c
                    && read_c(i2) == c;
                let mut used_half4: Option<[u16; 4]> = None;
                if !(valid_c && c[3] > 0.001) {
                    if let Some(h) = read_c_half4(i0) {
                        if read_c_half4(i1) == Some(h) && read_c_half4(i2) == Some(h) {
                            c = h.map(|v| f16_to_u8(v) as f32 / 255.0);
                            valid_c = true;
                            used_half4 = Some(h);
                        }
                    }
                }
                let is_clear = c[0] < 0.001 && c[1] < 0.001 && c[2] < 0.001 && c[3] < 0.001;
                if valid_c && (c[3] > 0.001 || (is_clear && is_screen)) {
                    let (x0, y0, _, _) = read_v48(i0);
                    let (x1, y1, _, _) = read_v48(i1);
                    let (x2, y2, _, _) = read_v48(i2);
                    let blend = !is_clear && c[3] < 0.999;
                    let (rb, gb, bb, ab) = (f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2]), f32_to_u8(c[3]));
                    if t + 1 < tri_count {
                        let j0 = tri_vert(t + 1, 0);
                        let j1 = tri_vert(t + 1, 1);
                        let j2 = tri_vert(t + 1, 2);
                        let same_color = if let Some(h) = used_half4 {
                            read_c_half4(j0) == Some(h)
                                && read_c_half4(j1) == Some(h)
                                && read_c_half4(j2) == Some(h)
                        } else {
                            read_c(j0) == c && read_c(j1) == c && read_c(j2) == c
                        };
                        if same_color {
                            let (ax0, ay0, _, _) = read_v48(j0);
                            let (ax1, ay1, _, _) = read_v48(j1);
                            let (ax2, ay2, _, _) = read_v48(j2);
                            let xs = [x0, x1, x2, ax0, ax1, ax2];
                            let ys = [y0, y1, y2, ay0, ay1, ay2];
                            let min_x = xs.iter().copied().fold(f32::MAX, f32::min);
                            let max_x = xs.iter().copied().fold(f32::MIN, f32::max);
                            let min_y = ys.iter().copied().fold(f32::MAX, f32::min);
                            let max_y = ys.iter().copied().fold(f32::MIN, f32::max);
                            let area1 = ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)).abs();
                            let area2 = ((ax1 - ax0) * (ay2 - ay0) - (ay1 - ay0) * (ax2 - ax0)).abs();
                            if is_complementary_quad(&xs, &ys, min_x, max_x, min_y, max_y, area1, area2) {
                                let rx0 = (min_x.max(0.0) as usize).max(sc_x0);
                                let ry0 = (min_y.max(0.0) as usize).max(sc_y0);
                                let rx1 = ((max_x + 0.5).max(0.0) as usize).min(sc_x1);
                                let ry1 = ((max_y + 0.5).max(0.0) as usize).min(sc_y1);
                                unsafe {
                                    fill_solid_rect(root, depth, target, rx0, ry0, rx1, ry1, bb, gb, rb, ab, blend);
                                }
                                t += 2;
                                continue;
                            }
                        }
                    }
                    unsafe {
                        rasterize_solid_tri(
                            root, depth, target, sc_x0, sc_y0, sc_x1, sc_y1,
                            x0, y0, x1, y1, x2, y2, bb, gb, rb, ab, blend,
                        );
                    }
                }
                t += 1;
            }
        }
        return;
    }

    if active_tex.is_none() {
        // Format A: Solid-Color — 32 bytes/vertex: (r, g, b, a, x, y, _, _)
        let mut t = 0usize;
        while t < tri_count {
            let i0 = tri_vert(t, 0) as u64;
            let i1 = tri_vert(t, 1) as u64;
            let i2 = tri_vert(t, 2) as u64;
            let r = unsafe { read_gpu_f32(root, depth, vb_base + i0 * 32) };
            let g = unsafe { read_gpu_f32(root, depth, vb_base + i0 * 32 + 4) };
            let b = unsafe { read_gpu_f32(root, depth, vb_base + i0 * 32 + 8) };
            let a = unsafe { read_gpu_f32(root, depth, vb_base + i0 * 32 + 12) };
            let x0 = unsafe { read_gpu_f32(root, depth, vb_base + i0 * 32 + 16) };
            let y0 = unsafe { read_gpu_f32(root, depth, vb_base + i0 * 32 + 20) };
            let x1 = unsafe { read_gpu_f32(root, depth, vb_base + i1 * 32 + 16) };
            let y1 = unsafe { read_gpu_f32(root, depth, vb_base + i1 * 32 + 20) };
            let x2 = unsafe { read_gpu_f32(root, depth, vb_base + i2 * 32 + 16) };
            let y2 = unsafe { read_gpu_f32(root, depth, vb_base + i2 * 32 + 20) };
            let ok = r.is_finite() && g.is_finite() && b.is_finite() && a.is_finite()
                && x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite();
            if ok {
                // Check if consecutive pair (t, t+1) forms an axis-aligned rectangle
                if t + 1 < tri_count {
                    let j0 = tri_vert(t + 1, 0) as u64;
                    let j1 = tri_vert(t + 1, 1) as u64;
                    let j2 = tri_vert(t + 1, 2) as u64;
                    let ax0 = unsafe { read_gpu_f32(root, depth, vb_base + j0 * 32 + 16) };
                    let ay0 = unsafe { read_gpu_f32(root, depth, vb_base + j0 * 32 + 20) };
                    let ax1 = unsafe { read_gpu_f32(root, depth, vb_base + j1 * 32 + 16) };
                    let ay1 = unsafe { read_gpu_f32(root, depth, vb_base + j1 * 32 + 20) };
                    let ax2 = unsafe { read_gpu_f32(root, depth, vb_base + j2 * 32 + 16) };
                    let ay2 = unsafe { read_gpu_f32(root, depth, vb_base + j2 * 32 + 20) };
                    let xs = [x0, x1, x2, ax0, ax1, ax2];
                    let ys = [y0, y1, y2, ay0, ay1, ay2];
                    let min_x = xs.iter().copied().fold(f32::MAX, f32::min);
                    let max_x = xs.iter().copied().fold(f32::MIN, f32::max);
                    let min_y = ys.iter().copied().fold(f32::MAX, f32::min);
                    let max_y = ys.iter().copied().fold(f32::MIN, f32::max);
                    let area1 = ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)).abs();
                    let area2 = ((ax1 - ax0) * (ay2 - ay0) - (ay1 - ay0) * (ax2 - ax0)).abs();
                    if is_complementary_quad(&xs, &ys, min_x, max_x, min_y, max_y, area1, area2) {
                        let rx0 = (min_x.max(0.0) as usize).max(sc_x0);
                        let ry0 = (min_y.max(0.0) as usize).max(sc_y0);
                        let rx1 = ((max_x + 0.5).max(0.0) as usize).min(sc_x1);
                        let ry1 = ((max_y + 0.5).max(0.0) as usize).min(sc_y1);
                        let is_clear = r < 0.001 && g < 0.001 && b < 0.001 && a < 0.001;
                        unsafe {
                            fill_solid_rect(
                                root, depth, target, rx0, ry0, rx1, ry1,
                                f32_to_u8(b), f32_to_u8(g), f32_to_u8(r), f32_to_u8(a),
                                !is_clear && a < 0.999,
                            );
                        }
                        t += 2;
                        continue;
                    }
                }
                let is_clear = r < 0.001 && g < 0.001 && b < 0.001 && a < 0.001;
                unsafe {
                    rasterize_solid_tri(
                        root, depth, target, sc_x0, sc_y0, sc_x1, sc_y1,
                        x0, y0, x1, y1, x2, y2,
                        f32_to_u8(b), f32_to_u8(g), f32_to_u8(r), f32_to_u8(a),
                        !is_clear && a < 0.999,
                    );
                }
            }
            t += 1;
        }
        return;
    }

    let Some(src_tex) = active_tex else {
        return;
    };

    // Detect vertex layout strictly from vertex data (never assume frag_buf[0] != 0 implies stride 24!):
    // Format B (24B/vert): (x, y, u_norm, v_norm, alpha, 0.0), repeated every 6 floats (f5 == 0.0 && f11 == 0.0)
    // Format C (16B/vert): (x, y, u, v), repeated every 4 floats
    let probe_base = vb_base + (tri_vert(0, 0) as u64) * 24;
    let f2 = unsafe { read_gpu_f32(root, depth, probe_base + 8) };
    let f3 = unsafe { read_gpu_f32(root, depth, probe_base + 12) };
    let f4 = unsafe { read_gpu_f32(root, depth, probe_base + 16) };
    let f5 = unsafe { read_gpu_f32(root, depth, probe_base + 20) };
    let f11 = unsafe { read_gpu_f32(root, depth, probe_base + 44) };
    let is_stride24 = f2 >= -0.05
        && f2 <= 1.05
        && f3 >= -0.05
        && f3 <= 1.05
        && f4 >= 0.0
        && f4 <= 1.05
        && f5.abs() < 0.01
        && f11.abs() < 0.01;
    let stride: u64 = if is_stride24 { 24 } else { 16 };
    // SkyLight triple-buffer damage copies (`1280x800 b3a8 -> b3a8`, stride 16, no ftex[3]/fb[0])
    // must overwrite stale pixels including transparent/cleared `a == 0` regions.
    let is_swapchain_copy = is_screen
        && !is_stride24
        && src_tex.width == target.width
        && src_tex.height == target.height
        && src_tex.is_bgr10()
        && target.is_bgr10()
        && frag_tex[3] == 0
        && frag_buf[0].0 == 0;
    let alpha_blend = !is_swapchain_copy;

    let read_v = |idx: u32| -> (f32, f32, f32, f32, f32) {
        let p = vb_base + (idx as u64) * stride;
        let x = unsafe { read_gpu_f32(root, depth, p) };
        let y = unsafe { read_gpu_f32(root, depth, p + 4) };
        let u = unsafe { read_gpu_f32(root, depth, p + 8) };
        let v = unsafe { read_gpu_f32(root, depth, p + 12) };
        let a = if is_stride24 {
            let av = unsafe { read_gpu_f32(root, depth, p + 16) };
            if av.is_finite() && av >= 0.0 { av } else { 1.0 }
        } else {
            1.0
        };
        (x, y, u, v, a)
    };

    // Detect SkyLight 9-slice window drop-shadow pass (e.g. blurred 161x161 / 249x249 BGRA
    // shadow mask at ftex[0] paired with 27x27 A8 rounded-rect cutout mask at ftex[3]).
    // Partial-damage redraws (e.g. 5px strip under menu bar) reuse the exact same shadow PSO
    // with `tri_count < 12` and `ftex[3] == 0`, so cache confirmed shadow PSO IDs in `SW`.
    let is_square_shadow_tex = is_screen
        && !src_tex.is_a8()
        && frag_tex[0] != 0
        && src_tex.width == src_tex.height
        && src_tex.width >= 64
        && src_tex.width <= 512;
    let is_full_shadow_9slice = is_square_shadow_tex && frag_tex[3] != 0 && tri_count >= 12;
    let is_skylight_shadow_bgra = if is_full_shadow_9slice {
        unsafe {
            let sw = &mut *core::ptr::addr_of_mut!(SW);
            record_shadow_pso(&mut sw.shadow_psos, &mut sw.shadow_pso_count, pso_id);
        }
        true
    } else if is_square_shadow_tex {
        unsafe {
            let sw = &*core::ptr::addr_of!(SW);
            has_shadow_pso(&sw.shadow_psos[..sw.shadow_pso_count], pso_id)
        }
    } else {
        false
    };

    let a8_screen_tint: Option<[f32; 4]> = if is_screen && (src_tex.is_a8() || is_skylight_shadow_bgra) {
        let frag_tint = if frag_buf[0].0 != 0 {
            unsafe { resolve_buffer(root, depth, res_table, frag_buf[0].0) }.and_then(|(bgva, blen)| {
                let boff = frag_buf[0].1;
                if blen == 0 || boff.saturating_add(16) <= blen {
                    let c = [0u64, 4, 8, 12].map(|off| unsafe { read_gpu_f32(root, depth, bgva + boff + off) });
                    if c.iter().all(|v| v.is_finite())
                        && c[3] > 0.0
                        && c[3] <= 1.0
                        && c[..3].iter().all(|&v| v >= 0.0 && v <= c[3] + 1e-3)
                    {
                        return Some(c);
                    }
                }
                None
            })
        } else {
            None
        };
        if is_skylight_shadow_bgra {
            // SkyLight BGRA 9-slice shadow mask (window cutout lives in ftex[3]/ftex[4] shader):
            // always skip even when frag_buf[0] passes the tint heuristic (frag_buf[0] can hold
            // non-shadow floats like [0,1,1,1] that paint a solid cyan box over dropdown menus!).
            return;
        } else if frag_tint.is_some() {
            frag_tint
        } else if src_tex.width >= 64 && src_tex.height >= 64 {
            // SkyLight 9-slice window drop-shadow mask fallback when no valid frag_buf tint exists
            Some([0.0, 0.0, 0.0, 1.0])
        } else {
            None
        }
    } else {
        None
    };

    let mut t = 0usize;
    while t < tri_count {
        let (x0, y0, u0, v0, a0) = read_v(tri_vert(t, 0));
        let (x1, y1, u1, v1, _) = read_v(tri_vert(t, 1));
        let (x2, y2, u2, v2, _) = read_v(tri_vert(t, 2));
        let a = a0.clamp(0.0, 1.0);
        let tint = if let Some(c) = a8_screen_tint {
            [c[0] * a, c[1] * a, c[2] * a, c[3] * a]
        } else {
            [a; 4]
        };
        let ok = x0.is_finite() && y0.is_finite() && u0.is_finite() && v0.is_finite()
            && x1.is_finite() && y1.is_finite() && u1.is_finite() && v1.is_finite()
            && x2.is_finite() && y2.is_finite() && u2.is_finite() && v2.is_finite();
        if ok {
            // Fast path: consecutive triangles (t, t+1) forming an axis-aligned rectangle
            if t + 1 < tri_count {
                let (ax0, ay0, au0, av0, _) = read_v(tri_vert(t + 1, 0));
                let (ax1, ay1, au1, av1, _) = read_v(tri_vert(t + 1, 1));
                let (ax2, ay2, au2, av2, _) = read_v(tri_vert(t + 1, 2));
                if ax0.is_finite() && ay0.is_finite() && au0.is_finite() && av0.is_finite()
                    && ax1.is_finite() && ay1.is_finite() && au1.is_finite() && av1.is_finite()
                    && ax2.is_finite() && ay2.is_finite() && au2.is_finite() && av2.is_finite()
                {
                    let xs = [x0, x1, x2, ax0, ax1, ax2];
                    let ys = [y0, y1, y2, ay0, ay1, ay2];
                    let us = [u0, u1, u2, au0, au1, au2];
                    let vs = [v0, v1, v2, av0, av1, av2];
                    let min_x = xs.iter().copied().fold(f32::MAX, f32::min);
                    let max_x = xs.iter().copied().fold(f32::MIN, f32::max);
                    let min_y = ys.iter().copied().fold(f32::MAX, f32::min);
                    let max_y = ys.iter().copied().fold(f32::MIN, f32::max);
                    let area1 = ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)).abs();
                    let area2 = ((ax1 - ax0) * (ay2 - ay0) - (ay1 - ay0) * (ax2 - ax0)).abs();
                    if is_complementary_quad(&xs, &ys, min_x, max_x, min_y, max_y, area1, area2) {
                        if let Some((u_min_x, v_min_y, u_max_x, v_max_y)) =
                            axis_aligned_quad_uv(&xs, &ys, &us, &vs, min_x, max_x, min_y, max_y)
                        {
                            unsafe {
                                emit_clipped_textured_quad(
                                    root, depth, target, &src_tex,
                                    sc_x0, sc_y0, sc_x1, sc_y1,
                                    min_x, min_y, max_x, max_y,
                                    u_min_x, v_min_y, u_max_x, v_max_y,
                                    tint, alpha_blend,
                                );
                            }
                            t += 2;
                            continue;
                        }
                    }
                }
            }
            // General triangle fallback (handles rounded corners, fans, arbitrary indexed meshes)
            let normalized = u0.max(u1).max(u2) <= 1.05
                && v0.max(v1).max(v2) <= 1.05
                && u0.min(u1).min(u2) >= -0.05
                && v0.min(v1).min(v2) >= -0.05;
            let (su0, sv0, su1, sv1, su2, sv2) = if normalized {
                let sw_f = src_tex.width as f32;
                let sh_f = src_tex.height as f32;
                (u0 * sw_f, v0 * sh_f, u1 * sw_f, v1 * sh_f, u2 * sw_f, v2 * sh_f)
            } else {
                (u0, v0, u1, v1, u2, v2)
            };
            unsafe {
                rasterize_textured_tri(
                    root, depth, target, &src_tex,
                    sc_x0, sc_y0, sc_x1, sc_y1,
                    x0, y0, su0, sv0,
                    x1, y1, su1, sv1,
                    x2, y2, su2, sv2,
                    tint, alpha_blend,
                );
            }
        }
        t += 1;
    }
}

/// Execute one `VCh 1 op=0x43` (`APVCmdExecIndirect3`) serialized Metal command buffer.
pub unsafe fn exec_indirect(
    root: u64,
    depth: u32,
    res_table: u64,
    desc_pt: u64,
    cmd_gva: u64,
    cmd_size: u32,
) {
    if root == 0 || cmd_size < 16 || cmd_size > 0x40000 {
        return;
    }
    let first = unsafe { read_gpu_u32(root, depth, cmd_gva) };
    if matches!(first, 0x424c544d | 0xdec04342 | 0x0b17c0de) {
        unsafe { on_resource_create(root, depth, cmd_gva, cmd_size as usize) };
        return;
    }
    let total_sz = first.min(cmd_size);
    let enc_type = unsafe { read_gpu_u32(root, depth, cmd_gva + 4) };
    let sw = unsafe { &mut *core::ptr::addr_of_mut!(SW) };

    // Encoder type 2: MTLBlitCommandEncoder
    if enc_type == 2 {
        let mut off = 8u32;
        while off + 8 <= total_sz {
            let op = unsafe { read_gpu_u32(root, depth, cmd_gva + off as u64) };
            let sz = unsafe { read_gpu_u32(root, depth, cmd_gva + off as u64 + 4) };
            if sz < 8 || sz > total_sz - off {
                break;
            }
            if op == 0x12c && sz >= 0x48 {
                let src_id = unsafe { read_gpu_u32(root, depth, cmd_gva + off as u64 + 0x08) };
                let dst_id = unsafe { read_gpu_u32(root, depth, cmd_gva + off as u64 + 0x0c) };
                let src_off = unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x10) };
                let src_bpr = unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x18) } as usize;
                let w = (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x28) } as usize).min(4096);
                let h = (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x30) } as usize).min(4096);
                let dst_ox = if sz >= 0x50 {
                    (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x40) } as usize).min(4096)
                } else {
                    0
                };
                let dst_oy = if sz >= 0x58 {
                    (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x48) } as usize).min(4096)
                } else {
                    0
                };
                if w > 0 && h > 0 {
                    if res_table != 0 && dst_id != 0 {
                        let ev = res_table.wrapping_add((dst_id as u64) * 12);
                        let rtype = unsafe { read_gpu_u32(root, depth, ev) } & 0xff;
                        if rtype == 2 || rtype == 12 {
                            let dva = unsafe { read_gpu_u64(root, depth, ev + 4) };
                            let pfn = unsafe { read_gpu_u32(root, depth, dva + 8) } as u64;
                            let desc_w = unsafe { read_gpu_u32(root, depth, dva + 0x3c) } as usize;
                            let desc_h = unsafe { read_gpu_u32(root, depth, dva + 0x40) } as usize;
                            if pfn != 0 && !(desc_w > 0 && desc_w <= 4096 && desc_h > 0 && desc_h <= 4096) {
                                unsafe {
                                    cache_tex_dims(
                                        dst_id,
                                        pfn << 14,
                                        (dst_ox + w) as u32,
                                        (dst_oy + h) as u32,
                                        src_bpr as u32,
                                    );
                                }
                            }
                        }
                    }
                    if let (Some((src_gva, src_len)), Some(dst_tex)) = (
                        unsafe { resolve_buffer(root, depth, res_table, src_id) },
                        unsafe { resolve_texture(root, depth, res_table, desc_pt, dst_id) },
                    ) {
                        let bpp = dst_tex.bpp();
                        if bpp > 0 && src_bpr >= w * bpp && src_bpr <= 1 << 18 {
                            // A linear BGRA buffer can use the same checked physical
                            // copy path as a texture. Respect the buffer subrange.
                            let bytes = ((h - 1) * src_bpr + w * bpp) as u64;
                            if dst_tex.pixfmt == BGRA && dst_ox + w <= dst_tex.width
                                && dst_oy + h <= dst_tex.height && src_off <= src_len
                                && bytes <= src_len - src_off
                                && let Some(gva) = src_gva.checked_add(src_off)
                            {
                                let src = TexInfo { backing: Backing::GpuVa { gva },
                                    width: w, height: h, bpr: src_bpr, pixfmt: BGRA };
                                let filled = unsafe { upload_color(root, depth, &src) }
                                    .is_some_and(|color| unsafe { gpu_fill(root, depth, &dst_tex,
                                        [dst_ox, dst_oy, w, h], color) });
                                if filled || unsafe { gpu_texture(root, depth, &dst_tex, &src,
                                    [dst_ox, dst_oy, dst_ox+w, dst_oy+h],
                                    [0.,0.,w as f32,h as f32], [1.;4], false) } {
                                    off += sz;
                                    continue;
                                }
                            }
                            record(Path::Software);
                            let mut dst_cache = PageCache::new();
                            let mut nz = 0usize;
                            for y in 0..h {
                                for x in 0..w {
                                    let saddr = src_gva.wrapping_add(src_off).wrapping_add((y * src_bpr + x * bpp) as u64);
                                    if bpp == 1 {
                                        let v = unsafe { read_gpu_u8(root, depth, saddr) };
                                        if v != 0 { nz += 1; }
                                        unsafe { write_pixel_cached(root, depth, &dst_tex, &mut dst_cache, dst_ox + x, dst_oy + y, v, v, v, v, false) };
                                    } else if bpp == 2 {
                                        let r = unsafe { read_gpu_u8(root, depth, saddr) };
                                        let a = unsafe { read_gpu_u8(root, depth, saddr.wrapping_add(1)) };
                                        if r != 0 || a != 0 { nz += 1; }
                                        unsafe { write_pixel_cached(root, depth, &dst_tex, &mut dst_cache, dst_ox + x, dst_oy + y, r, r, r, a, false) };
                                    } else if bpp == 8 {
                                        let px64 = unsafe { read_gpu_u64(root, depth, saddr) };
                                        if px64 != 0 { nz += 1; }
                                        let dx = dst_ox + x;
                                        let dy = dst_oy + y;
                                        if dx < dst_tex.width && dy < dst_tex.height {
                                            if let Some(dst_pa) = unsafe {
                                                dst_cache.resolve_addr(root, depth, &dst_tex, dy * dst_tex.bpr + dx * 8)
                                            } {
                                                if valid_guest_range(dst_pa, 8) {
                                                    unsafe { core::ptr::write_unaligned(dst_pa as *mut u64, px64) };
                                                }
                                            }
                                        }
                                    } else {
                                        let px = unsafe { read_gpu_u32(root, depth, saddr) };
                                        if px != 0 { nz += 1; }
                                        let dx = dst_ox + x;
                                        let dy = dst_oy + y;
                                        if dx < dst_tex.width && dy < dst_tex.height {
                                            if let Some(dst_pa) = unsafe {
                                                dst_cache.resolve_addr(root, depth, &dst_tex, dy * dst_tex.bpr + dx * 4)
                                            } {
                                                if valid_guest_range(dst_pa, 4) {
                                                    unsafe { core::ptr::write_unaligned(dst_pa as *mut u32, px) };
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            sw.blit_log_count += 1;
                            if sw.blit_log_count <= 6 {
                                let _ = writeln!(
                                    SerialPort,
                                    "[metal-sw] BLIT#{} buf=0x{:x}->tex=0x{:x} {}x{} bpr={} bpp={} nz={}",
                                    sw.blit_log_count, src_id, dst_id, w, h, src_bpr, bpp, nz
                                );
                            }
                        }
                    }
                }
            } else if (op == 0x12f || op == 0x130) && sz >= 0x50 {
                let src_id = unsafe { read_gpu_u32(root, depth, cmd_gva + off as u64 + 0x08) };
                let dst_id = unsafe { read_gpu_u32(root, depth, cmd_gva + off as u64 + 0x0c) };
                let sx0 = (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x10) } as usize).min(4096);
                let sy0 = (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x18) } as usize).min(4096);
                let cw = (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x28) } as usize).min(4096);
                let ch = (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x30) } as usize).min(4096);
                let dx0 = (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x40) } as usize).min(4096);
                let dy0 = (unsafe { read_gpu_u64(root, depth, cmd_gva + off as u64 + 0x48) } as usize).min(4096);
                if cw > 0 && ch > 0 {
                    if let (Some(src_tex), Some(dst_tex)) = (
                        unsafe { resolve_texture(root, depth, res_table, desc_pt, src_id) },
                        unsafe { resolve_texture(root, depth, res_table, desc_pt, dst_id) },
                    ) {
                        unsafe {
                            blit_textured_rect(
                                root, depth, &dst_tex, &src_tex,
                                dx0, dy0, dx0 + cw, dy0 + ch,
                                sx0 as f32, sy0 as f32, (sx0 + cw) as f32, (sy0 + ch) as f32,
                                [1.;4], false,
                            );
                        }
                    }
                }
            }
            off += sz;
        }
        return;
    }

    // Encoder type 0: MTLRenderCommandEncoder
    if enc_type != 0 {
        return;
    }

    let mut target = TexInfo::EMPTY;
    let mut sc_x0: usize = 0;
    let mut sc_y0: usize = 0;
    let mut sc_x1: usize = 4096;
    let mut sc_y1: usize = 4096;
    let mut pso_id: u32 = 0;
    let mut frag_tex: [u32; 32] = [0; 32];
    let mut frag_tex_fresh_mask: u32 = 0;
    let mut vert_buf: [(u32, u64); 32] = [(0, 0); 32];
    let mut frag_buf: [(u32, u64); 32] = [(0, 0); 32];

    let mut off = 8u32;
    while off + 8 <= total_sz {
        let op = unsafe { read_gpu_u32(root, depth, cmd_gva + off as u64) };
        let sz = unsafe { read_gpu_u32(root, depth, cmd_gva + off as u64 + 4) };
        if sz < 8 || sz > total_sz - off {
            break;
        }
        let base = cmd_gva + off as u64;
        match op {
            0x1a => {
                if sz >= 0x70 {
                    let color0_id = unsafe { read_gpu_u32(root, depth, base + 0x54) };
                    let actions = unsafe { read_gpu_u32(root, depth, base + 0x68) };
                    let load_action = actions & 0xffff;
                    if let Some(t) = unsafe { resolve_texture(root, depth, res_table, desc_pt, color0_id) } {
                        target = t;
                        sc_x0 = 0;
                        sc_y0 = 0;
                        sc_x1 = t.width;
                        sc_y1 = t.height;
                        if load_action == 2 {
                            let (cr, cg, cb, ca) = if sz >= 0x90 {
                                let r = unsafe { read_gpu_f64(root, depth, base + 0x70) };
                                let g = unsafe { read_gpu_f64(root, depth, base + 0x78) };
                                let b = unsafe { read_gpu_f64(root, depth, base + 0x80) };
                                let a = unsafe { read_gpu_f64(root, depth, base + 0x88) };
                                (
                                    f32_to_u8(r as f32),
                                    f32_to_u8(g as f32),
                                    f32_to_u8(b as f32),
                                    f32_to_u8(a as f32),
                                )
                            } else {
                                (0, 0, 0, 0)
                            };
                            unsafe { tex_clear(root, depth, &target, cb, cg, cr, ca) };
                        }
                    } else if color0_id != 0 && sw.bad_rt_log_count < 6 {
                        sw.bad_rt_log_count += 1;
                        let ev = res_table.wrapping_add((color0_id as u64) * 12);
                        let w0 = unsafe { read_gpu_u32(root, depth, ev) };
                        let dva = unsafe { read_gpu_u64(root, depth, ev + 4) };
                        let d0 = unsafe { read_gpu_u32(root, depth, dva) };
                        let d1 = unsafe { read_gpu_u32(root, depth, dva + 4) };
                        let d2 = unsafe { read_gpu_u32(root, depth, dva + 8) };
                        let dw = unsafe { read_gpu_u32(root, depth, dva + 0x3c) };
                        let dh = unsafe { read_gpu_u32(root, depth, dva + 0x40) };
                        let _ = writeln!(
                            SerialPort,
                            "[metal-sw] Unresolved RT color0=0x{:x} rtype={} dva=0x{:x} d=({:x},{:x},{:x}) wh=({},{})",
                            color0_id, w0 & 0xff, dva, d0, d1, d2, dw, dh
                        );
                    }
                }
            }
            0x82 => {} // setViewport (vertex coordinates are already in pixel space)
            0x75 => {
                if sz >= 0x28 {
                    let sx = unsafe { read_gpu_u64(root, depth, base + 0x08) } as usize;
                    let sy = unsafe { read_gpu_u64(root, depth, base + 0x10) } as usize;
                    let sw_r = unsafe { read_gpu_u64(root, depth, base + 0x18) } as usize;
                    let sh_r = unsafe { read_gpu_u64(root, depth, base + 0x20) } as usize;
                    sc_x0 = sx.min(target.width);
                    sc_y0 = sy.min(target.height);
                    sc_x1 = sx.saturating_add(sw_r).min(target.width);
                    sc_y1 = sy.saturating_add(sh_r).min(target.height);
                }
            }
            0x74 => {
                if sz >= 12 {
                    pso_id = unsafe { read_gpu_u32(root, depth, base + 8) };
                    frag_tex_fresh_mask = 0;
                }
            }
            0x72 => {
                if sz >= 20 {
                    let slot = unsafe { read_gpu_u32(root, depth, base + 8) } as usize;
                    let cnt = unsafe { read_gpu_u32(root, depth, base + 12) } as usize;
                    for i in 0..cnt {
                        if slot + i < 32 && (16 + i * 4 + 4) <= sz as usize {
                            frag_tex[slot + i] = unsafe { read_gpu_u32(root, depth, base + 16 + (i as u64) * 4) };
                            frag_tex_fresh_mask |= 1u32 << (slot + i);
                        }
                    }
                }
            }
            0x7d => {
                if sz >= 28 {
                    let slot = unsafe { read_gpu_u32(root, depth, base + 8) } as usize;
                    let cnt = (unsafe { read_gpu_u32(root, depth, base + 12) } as usize).max(1);
                    for i in 0..cnt {
                        let eo = 16 + (i as u64) * 12;
                        if slot + i < 32 && (eo + 12) <= sz as u64 {
                            let buf_id = unsafe { read_gpu_u32(root, depth, base + eo) };
                            let buf_off = unsafe { read_gpu_u64(root, depth, base + eo + 4) };
                            vert_buf[slot + i] = (buf_id, buf_off);
                        }
                    }
                }
            }
            0x7e => {
                if sz >= 20 {
                    let slot = unsafe { read_gpu_u32(root, depth, base + 8) } as usize;
                    let buf_off = unsafe { read_gpu_u64(root, depth, base + 12) };
                    if slot < 32 {
                        vert_buf[slot].1 = buf_off;
                    }
                }
            }
            0x6e => {
                if sz >= 28 {
                    let slot = unsafe { read_gpu_u32(root, depth, base + 8) } as usize;
                    let cnt = (unsafe { read_gpu_u32(root, depth, base + 12) } as usize).max(1);
                    for i in 0..cnt {
                        let eo = 16 + (i as u64) * 12;
                        if slot + i < 32 && (eo + 12) <= sz as u64 {
                            let buf_id = unsafe { read_gpu_u32(root, depth, base + eo) };
                            let buf_off = unsafe { read_gpu_u64(root, depth, base + eo + 4) };
                            frag_buf[slot + i] = (buf_id, buf_off);
                        }
                    }
                }
            }
            0x6f => {
                if sz >= 20 {
                    let slot = unsafe { read_gpu_u32(root, depth, base + 8) } as usize;
                    let buf_off = unsafe { read_gpu_u64(root, depth, base + 12) };
                    if slot < 32 {
                        frag_buf[slot].1 = buf_off;
                    }
                }
            }
            0x01 => {
                // drawPrimitives:vertexStart:vertexCount: (16-bit compact)
                if sz >= 16 {
                    let prim = unsafe { read_gpu_u32(root, depth, base + 8) } & 0xffff;
                    let w3 = unsafe { read_gpu_u32(root, depth, base + 12) };
                    let vstart = (w3 & 0xffff) as usize;
                    let vcnt = (w3 >> 16) as usize;
                    unsafe {
                        exec_draw(
                            sw, root, depth, res_table, desc_pt, &target,
                            sc_x0, sc_y0, sc_x1, sc_y1, pso_id, prim, vstart, vcnt, 1,
                            None, &frag_tex, frag_tex_fresh_mask, &vert_buf, &frag_buf,
                        );
                    }
                }
            }
            0x00 => {
                // drawPrimitives:vertexStart:vertexCount: (64-bit wide)
                if sz >= 28 {
                    let prim = unsafe { read_gpu_u32(root, depth, base + 8) } & 0xffff;
                    let vstart = unsafe { read_gpu_u64(root, depth, base + 12) } as usize;
                    let vcnt = unsafe { read_gpu_u64(root, depth, base + 20) } as usize;
                    unsafe {
                        exec_draw(
                            sw, root, depth, res_table, desc_pt, &target,
                            sc_x0, sc_y0, sc_x1, sc_y1, pso_id, prim, vstart, vcnt, 1,
                            None, &frag_tex, frag_tex_fresh_mask, &vert_buf, &frag_buf,
                        );
                    }
                }
            }
            0x03 => {
                // drawPrimitives:vertexStart:vertexCount:instanceCount: (16-bit compact)
                if sz >= 16 {
                    let w2 = unsafe { read_gpu_u32(root, depth, base + 8) };
                    let w3 = unsafe { read_gpu_u32(root, depth, base + 12) };
                    let vstart = (w2 & 0xffff) as usize;
                    let vcnt = (w2 >> 16) as usize;
                    let inst_cnt = (w3 & 0xffff) as usize;
                    let prim = (w3 >> 16) & 0xffff;
                    unsafe {
                        exec_draw(
                            sw, root, depth, res_table, desc_pt, &target,
                            sc_x0, sc_y0, sc_x1, sc_y1, pso_id, prim, vstart, vcnt, inst_cnt,
                            None, &frag_tex, frag_tex_fresh_mask, &vert_buf, &frag_buf,
                        );
                    }
                }
            }
            0x02 => {
                // drawPrimitives:vertexStart:vertexCount:instanceCount: (64-bit wide)
                if sz >= 36 {
                    let vstart = unsafe { read_gpu_u64(root, depth, base + 8) } as usize;
                    let vcnt = unsafe { read_gpu_u64(root, depth, base + 16) } as usize;
                    let inst_cnt = unsafe { read_gpu_u64(root, depth, base + 24) } as usize;
                    let prim = unsafe { read_gpu_u32(root, depth, base + 32) } & 0xffff;
                    unsafe {
                        exec_draw(
                            sw, root, depth, res_table, desc_pt, &target,
                            sc_x0, sc_y0, sc_x1, sc_y1, pso_id, prim, vstart, vcnt, inst_cnt,
                            None, &frag_tex, frag_tex_fresh_mask, &vert_buf, &frag_buf,
                        );
                    }
                }
            }
            0x07 | 0x09 => {
                // drawIndexedPrimitives (16-bit compact; op=0x9 adds u16 instanceCount at +20)
                if sz >= 20 {
                    let w2 = unsafe { read_gpu_u32(root, depth, base + 8) };
                    let prim = w2 & 0xffff;
                    let idx_type = (w2 >> 16) & 0xffff;
                    let idx_buf_id = unsafe { read_gpu_u32(root, depth, base + 12) };
                    let w4 = unsafe { read_gpu_u32(root, depth, base + 16) };
                    let idx_cnt = (w4 & 0xffff) as usize;
                    let idx_off = (w4 >> 16) as u64;
                    let inst_cnt = if op == 0x09 && sz >= 22 {
                        (unsafe { read_gpu_u16_unaligned(root, depth, base + 20) }) as usize
                    } else {
                        1
                    };
                    unsafe {
                        exec_draw(
                            sw, root, depth, res_table, desc_pt, &target,
                            sc_x0, sc_y0, sc_x1, sc_y1, pso_id, prim, 0, idx_cnt, inst_cnt,
                            Some((idx_buf_id, idx_off, idx_type)),
                            &frag_tex, frag_tex_fresh_mask, &vert_buf, &frag_buf,
                        );
                    }
                }
            }
            0x06 | 0x08 => {
                // drawIndexedPrimitives (64-bit wide; op=0x8 adds u64 instanceCount at +32)
                if sz >= 32 {
                    let w2 = unsafe { read_gpu_u32(root, depth, base + 8) };
                    let prim = w2 & 0xffff;
                    let idx_type = (w2 >> 16) & 0xffff;
                    let idx_buf_id = unsafe { read_gpu_u32(root, depth, base + 12) };
                    let idx_cnt = unsafe { read_gpu_u64(root, depth, base + 16) } as usize;
                    let idx_off = unsafe { read_gpu_u64(root, depth, base + 24) };
                    let inst_cnt = if op == 0x08 && sz >= 40 {
                        (unsafe { read_gpu_u64(root, depth, base + 32) }) as usize
                    } else {
                        1
                    };
                    unsafe {
                        exec_draw(
                            sw, root, depth, res_table, desc_pt, &target,
                            sc_x0, sc_y0, sc_x1, sc_y1, pso_id, prim, 0, idx_cnt, inst_cnt,
                            Some((idx_buf_id, idx_off, idx_type)),
                            &frag_tex, frag_tex_fresh_mask, &vert_buf, &frag_buf,
                        );
                    }
                }
            }
            0x70 => {} // sampler state
            _ => {
                let idx = (op as usize) & 0xff;
                let word = idx >> 6;
                let bit = 1u64 << (idx & 63);
                if (sw.seen_unknown_ops[word] & bit) == 0 {
                    sw.seen_unknown_ops[word] |= bit;
                    let mut com = SerialPort;
                    let _ = write!(
                        com,
                        "[metal-sw] Unknown render op=0x{:x} sz=0x{:x} dst={}x{} w=",
                        op, sz, target.width, target.height
                    );
                    let nwords = ((sz as usize).saturating_sub(8) / 4).min(6);
                    for k in 0..nwords {
                        let wv = unsafe { read_gpu_u32(root, depth, base + 8 + (k as u64) * 4) };
                        let _ = write!(com, "{:08x} ", wv);
                    }
                    let _ = writeln!(com);
                }
            }
        }
        off += sz;
    }
}

#[cfg(test)]
mod compositor_tests {
    use super::*;

    #[test]
    fn hardware_formats_and_heap_offset() {
        assert_eq!(mtl_pf_to_fourcc(80), BGRA);
        assert_eq!(mtl_pf_to_fourcc(81), BGRA);
        for pf in [0, 1, 10, 30, 70, 90, 94, u16::MAX] {
            assert_ne!(mtl_pf_to_fourcc(pf), BGRA);
        }
        let tex = TexInfo {
            backing: Backing::GpuVa { gva: 0x1234_0500 },
            width: 1920,
            height: 1200,
            bpr: 7680,
            pixfmt: BGRA,
        };
        let q = tex.quad([3, 7, 800, 900], [0.5; 4], true);
        assert_eq!(q.rt.offset, 0x500);
        assert_eq!(q.scissor, q.dst);
        assert!(q.blend == Blend::Premultiplied);
        assert_eq!(q.rgba, [0.5; 4]);
        assert_eq!(pack_pixel(1, 2, 3, 4, false), 0x04030201);
        // Verify BGR10A2 preserves 2-bit alpha (critical for transparent clears & window compositing)
        assert_eq!(pack_pixel(0, 0, 0, 0, true), 0x0000_0000);
        assert_eq!(unpack_pixel(0x0000_0000, true), (0, 0, 0, 0));
        assert_eq!(pack_pixel(255, 255, 255, 255, true), 0xFFFF_FFFF);
        assert_eq!(unpack_pixel(0xFFFF_FFFF, true), (255, 255, 255, 255));
        assert_eq!(unpack_pixel(pack_pixel(0x10, 0x20, 0x30, 85, true), true).3, 85);
        assert_eq!(unpack_pixel(pack_pixel(0x10, 0x20, 0x30, 170, true), true).3, 170);

        // Complementary right triangles (both diagonal splits) merge; duplicate right triangles do not.
        let xs_ok = [10.0, 110.0, 110.0, 110.0, 10.0, 10.0];
        let ys_ok = [20.0, 20.0, 70.0, 70.0, 70.0, 20.0];
        assert!(is_complementary_quad(&xs_ok, &ys_ok, 10.0, 110.0, 20.0, 70.0, 5000.0, 5000.0));
        let xs_dup = [10.0, 110.0, 10.0, 10.0, 110.0, 10.0];
        let ys_dup = [20.0, 20.0, 70.0, 20.0, 20.0, 70.0];
        assert!(!is_complementary_quad(&xs_dup, &ys_dup, 10.0, 110.0, 20.0, 70.0, 5000.0, 5000.0));

        assert_eq!(mtl_pf_to_fourcc(90), RGB10A2);
        assert_eq!(mtl_pf_to_fourcc(94), 0x6233_6138);
        assert_eq!(mtl_pf_to_fourcc(115), RGBA16F);
        assert_eq!(mtl_pf_to_fourcc(552), BGRA10_XR);
        assert_eq!(mtl_pf_to_fourcc(554), BGR10_XR);
        assert_eq!(TexInfo { pixfmt: 0, ..TexInfo::EMPTY }.bpp(), 0);
        assert_eq!(TexInfo { pixfmt: RGBA16F, ..TexInfo::EMPTY }.bpp(), 8);
        assert_eq!(TexInfo { pixfmt: BGRA10_XR, ..TexInfo::EMPTY }.bpp(), 8);
        assert_eq!(f16_to_u8(0x0000), 0);
        assert_eq!(f16_to_u8(0x3800), 128);
        assert_eq!(f16_to_u8(0x3C00), 255);
        assert_eq!(f16_to_u8(0x8000), 0);
        for v in [0u8, 1, 64, 128, 200, 254, 255] {
            assert_eq!(f16_to_u8(u8_to_f16(v)), v);
            assert_eq!(xr10_to_u8(u8_to_xr10(v)), v);
        }
        assert_eq!(xr10_to_u8(384), 0);
        assert_eq!(xr10_to_u8(894), 255);
        assert_eq!(xr10_to_u8(0), 0);
        assert_eq!(xr10_to_u8(1023), 255);
    }

    #[test]
    fn shadow_pso_cache_and_quad_uv_and_blend_math() {
        // SkyLight shadow PSO cache records unique IDs and matches partial-damage draws.
        let mut psos = [0u32; 8];
        let mut cnt = 0usize;
        assert!(!has_shadow_pso(&psos[..cnt], 0x60));
        record_shadow_pso(&mut psos, &mut cnt, 0x60);
        record_shadow_pso(&mut psos, &mut cnt, 0x60);
        assert_eq!(cnt, 1);
        assert!(has_shadow_pso(&psos[..cnt], 0x60));
        assert!(!has_shadow_pso(&psos[..cnt], 0x61));

        // Rounded premultiplied /255 blend helper matches exact integer rounding.
        assert_eq!(mul_div_255(255, 255), 255);
        assert_eq!(mul_div_255(255, 0), 0);
        assert_eq!(mul_div_255(128, 128), 64);
        assert_eq!(mul_div_255(200, 128), 100);

        // axis_aligned_quad_uv preserves flipped UVs and rejects rotated/skewed quads.
        let xs = [10.0, 110.0, 110.0, 110.0, 10.0, 10.0];
        let ys = [20.0, 20.0, 70.0, 70.0, 70.0, 20.0];
        let us_flip = [1.0, 0.0, 0.0, 0.0, 1.0, 1.0];
        let vs_flip = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(
            axis_aligned_quad_uv(&xs, &ys, &us_flip, &vs_flip, 10.0, 110.0, 20.0, 70.0),
            Some((1.0, 1.0, 0.0, 0.0))
        );
        let us_rot = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let vs_rot = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        assert_eq!(
            axis_aligned_quad_uv(&xs, &ys, &us_rot, &vs_rot, 10.0, 110.0, 20.0, 70.0),
            None
        );

        // A8/RG8 9-slice corner masks (27x27 windows, 14x14+slot4 dropdown menus) and vibrancy blurs.
        let a8_27 = TexInfo { width: 27, height: 27, pixfmt: 0x4138_2020, ..TexInfo::EMPTY };
        let rg8_27 = TexInfo { width: 27, height: 27, pixfmt: 0x5247_3820, ..TexInfo::EMPTY };
        let a8_14 = TexInfo { width: 14, height: 14, pixfmt: 0x4138_2020, ..TexInfo::EMPTY };
        let bgra_27 = TexInfo { width: 27, height: 27, pixfmt: BGRA, ..TexInfo::EMPTY };
        assert!(is_corner_mask_tex(&a8_27, false));
        assert!(is_corner_mask_tex(&rg8_27, false));
        assert!(is_corner_mask_tex(&a8_14, true));
        assert!(!is_corner_mask_tex(&a8_14, false));
        assert!(!is_corner_mask_tex(&bgra_27, true));

        let vib_74x7 = TexInfo { width: 74, height: 7, pixfmt: BGRA, ..TexInfo::EMPTY };
        let title_178x16 = TexInfo { width: 178, height: 16, pixfmt: 0x4138_2020, ..TexInfo::EMPTY };
        let term_585x371 = TexInfo { width: 585, height: 371, pixfmt: BGRA, ..TexInfo::EMPTY };
        let chrome_116x89 = TexInfo { width: 116, height: 89, pixfmt: BGRA, ..TexInfo::EMPTY };
        assert!(is_stretched_vibrancy_blur(true, 1280, 800, &vib_74x7, 570.0, 28.0, 1.0, 1.0));
        assert!(is_stretched_vibrancy_blur(false, 585, 371, &vib_74x7, 585.0, 28.0, 1.0, 1.0));
        assert!(!is_stretched_vibrancy_blur(false, 74, 7, &vib_74x7, 570.0, 28.0, 1.0, 1.0));
        assert!(!is_stretched_vibrancy_blur(true, 1280, 800, &title_178x16, 178.0, 16.0, 1.0, 1.0));
        // Menu-bar vibrancy crop (#3955: 1280x24, #4010: 143x18) from Terminal 585x371.
        assert!(is_stretched_vibrancy_blur(true, 1280, 800, &term_585x371, 1280.0, 24.0, 0.16, 0.22));
        assert!(is_stretched_vibrancy_blur(true, 1280, 800, &term_585x371, 143.0, 18.0, 0.16, 0.22));
        assert!(!is_stretched_vibrancy_blur(false, 585, 371, &term_585x371, 143.0, 18.0, 0.16, 0.22));
        // Normal 1:1 window blit and 9-slice top chrome border must NOT be filtered.
        assert!(!is_stretched_vibrancy_blur(true, 1280, 800, &term_585x371, 585.0, 371.0, 1.0, 1.0));
        assert!(!is_stretched_vibrancy_blur(true, 1280, 800, &chrome_116x89, 102.0, 6.0, 102.0, 6.0));
    }
}
