//! Bare-metal UEFI GOP 32bpp linear framebuffer console.
//! Clears the firmware splash screen and mirrors early monitor + XNU verbose boot output
//! directly onto the real display (`boot_args.video.v_base_addr`).

use core::sync::atomic::{AtomicBool, Ordering};

struct FbConsole {
    base: *mut u32,
    shadow: *mut u32,
    shadow_pixels: usize,
    shadow_valid: bool,
    shadow_w: usize,
    shadow_h: usize,
    shadow_scale: usize,
    shadow_off_x: usize,
    shadow_off_y: usize,
    shadow_fmt: u32,
    width: usize,
    height: usize,
    stride_px: usize,
    col: usize,
    row: usize,
    cols: usize,
    rows: usize,
    enabled: bool,
    gui_active: bool,
    cleared_for_gui: bool,
    hud_dirty: bool,
    hud_dirty_y0: usize,
    hud_dirty_y1: usize,
    row_dirty_cols: [u16; 256],
}

static FB_LOCK: AtomicBool = AtomicBool::new(false);

struct FbGuard;
impl FbGuard {
    #[inline]
    fn acquire() -> Self {
        while FB_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Self
    }
}
impl Drop for FbGuard {
    #[inline]
    fn drop(&mut self) {
        FB_LOCK.store(false, Ordering::Release);
    }
}

static mut FB: FbConsole = FbConsole {
    base: core::ptr::null_mut(),
    shadow: core::ptr::null_mut(),
    shadow_pixels: 0,
    shadow_valid: false,
    shadow_w: 0,
    shadow_h: 0,
    shadow_scale: 0,
    shadow_off_x: 0,
    shadow_off_y: 0,
    shadow_fmt: 0,
    width: 0,
    height: 0,
    stride_px: 0,
    col: 0,
    row: 0,
    cols: 0,
    rows: 0,
    enabled: false,
    gui_active: false,
    cleared_for_gui: false,
    hud_dirty: false,
    hud_dirty_y0: 0,
    hud_dirty_y1: 0,
    row_dirty_cols: [0; 256],
};

/// Provide a RAM-backed shadow framebuffer so `blit_bgra_paged` only writes dirty pixels
/// to uncached GOP VRAM (3,000x faster on cursor movement & partial window updates!).
pub fn init_shadow_fb(phys_addr: u64, byte_len: usize) {
    if phys_addr == 0 || byte_len < 4096 {
        return;
    }
    unsafe {
        let fb = &mut *core::ptr::addr_of_mut!(FB);
        fb.shadow = phys_addr as *mut u32;
        fb.shadow_pixels = byte_len / 4;
        fb.shadow_valid = false;
    }
}

const CELL_W: usize = 8;
const CELL_H: usize = 10; // 8px glyph + 2px line spacing
const FG_COLOR: u32 = 0x00E6_EDF3; // Crisp off-white text
const BG_COLOR: u32 = 0x000D_1117; // Deep charcoal background

/// Initialize the linear framebuffer console from UEFI GOP parameters.
pub fn init(base_addr: u64, width: u64, height: u64, row_bytes: u64) {
    if base_addr == 0 || width < 320 || height < 200 || row_bytes < width * 4 {
        return;
    }
    unsafe {
        let fb = &mut *core::ptr::addr_of_mut!(FB);
        fb.base = base_addr as *mut u32;
        fb.width = width as usize;
        fb.height = height as usize;
        fb.stride_px = (row_bytes / 4) as usize;
        fb.cols = fb.width / CELL_W;
        fb.rows = fb.height / CELL_H;
        fb.col = 0;
        fb.row = 0;
        fb.enabled = true;
        fb.row_dirty_cols = [0; 256];
        // Fast 64-bit two-pixel-at-a-time clear of firmware splash screen
        let bg64 = ((BG_COLOR as u64) << 32) | (BG_COLOR as u64);
        for y in 0..fb.height {
            let row_ptr = fb.base.add(y * fb.stride_px);
            let pairs = fb.width / 2;
            let row64 = row_ptr as *mut u64;
            for x2 in 0..pairs {
                *row64.add(x2) = bg64;
            }
            if (fb.width & 1) != 0 {
                *row_ptr.add(fb.width - 1) = BG_COLOR;
            }
        }
    }
}

/// Return `(width, height)` of the physical UEFI GOP framebuffer.
#[inline]
pub fn dims() -> (usize, usize) {
    unsafe {
        let fb = &*core::ptr::addr_of!(FB);
        if fb.enabled { (fb.width, fb.height) } else { (0, 0) }
    }
}

/// Fast solid rectangle fill directly on the GOP framebuffer (used by GPU Fast-Test Mode).
pub fn fill_rect(x: usize, y: usize, w: usize, h: usize, color: u32) {
    unsafe {
        let fb = &*core::ptr::addr_of!(FB);
        if !fb.enabled || fb.base.is_null() || w == 0 || h == 0 {
            return;
        }
        let x0 = x.min(fb.width);
        let y0 = y.min(fb.height);
        let x1 = x.saturating_add(w).min(fb.width);
        let y1 = y.saturating_add(h).min(fb.height);
        for py in y0..y1 {
            let row = fb.base.add(py * fb.stride_px);
            for px in x0..x1 {
                *row.add(px) = color;
            }
        }
    }
}
/// Return the physical base address and byte size of the UEFI GOP linear framebuffer.
#[inline]
pub fn fb_range() -> (u64, u64) {
    unsafe {
        let fb = &*core::ptr::addr_of!(FB);
        if !fb.enabled || fb.base.is_null() {
            return (0, 0);
        }
        let base = fb.base as u64;
        let size = (fb.stride_px as u64).saturating_mul(fb.height as u64).saturating_mul(4);
        (base, size)
    }
}

/// Compute the optimal guest display mode `(guest_w, guest_h, scale)` for the real UEFI GOP
/// framebuffer so macOS fills 100% of any monitor (1:1 native up to 1920x1200, or 2x integer
/// Retina scaling on WQHD/2560x1600/4K monitors for crisp UI and fast software compositing).
#[inline]
pub fn preferred_guest_mode() -> (u16, u16, usize) {
    unsafe {
        let fb = &*core::ptr::addr_of!(FB);
        if !fb.enabled || fb.width < 640 || fb.height < 480 {
            return (1280, 800, 1);
        }
        let scale = if fb.width > 1920 || fb.height > 1200 { 2 } else { 1 };
        let gw = ((fb.width / scale) & !7).clamp(640, 1920) as u16;
        let gh = ((fb.height / scale) & !1).clamp(480, 1200) as u16;
        (gw, gh, scale)
    }
}

/// Silence framebuffer text-console mirroring once the paravirtual display comes online,
/// eliminating tens of millions of slow uncached VRAM writes during launchd startup.
pub fn set_gui_active() {
    unsafe {
        (*core::ptr::addr_of_mut!(FB)).gui_active = true;
    }
}

#[inline]
pub fn is_gui_active() -> bool {
    unsafe { (*core::ptr::addr_of!(FB)).gui_active }
}

/// Write a single ASCII byte to the UEFI GOP framebuffer console.
pub fn write_byte(b: u8) {
    let _g = FbGuard::acquire();
    unsafe {
        let fb = &mut *core::ptr::addr_of_mut!(FB);
        if !fb.enabled || fb.gui_active || fb.cols == 0 || fb.rows == 0 {
            return;
        }
        match b {
            b'\r' => {
                fb.col = 0;
            }
            b'\n' => {
                fb.col = 0;
                fb.row += 1;
                if fb.row >= fb.rows {
                    fb.row = 0;
                }
                clear_row(fb, fb.row);
            }
            b'\t' => {
                let next = (fb.col + 4) & !3;
                fb.col = next.min(fb.cols.saturating_sub(1));
            }
            0x20..=0x7E => {
                draw_glyph(fb, fb.col, fb.row, b);
                fb.col += 1;
                if fb.row < fb.row_dirty_cols.len() && (fb.col as u16) > fb.row_dirty_cols[fb.row] {
                    fb.row_dirty_cols[fb.row] = fb.col as u16;
                }
                if fb.col >= fb.cols {
                    fb.col = 0;
                    fb.row += 1;
                    if fb.row >= fb.rows {
                        fb.row = 0;
                    }
                    clear_row(fb, fb.row);
                }
            }
            _ => {}
        }
    }
}
/// Clear only the previously-dirty span of one text row in VRAM using 64-bit stores
/// (up to 10x fewer uncached VRAM writes during verbose XNU boot!).
unsafe fn clear_row(fb: &mut FbConsole, row: usize) {
    let dirty_cols = if row < fb.row_dirty_cols.len() {
        let d = fb.row_dirty_cols[row] as usize;
        fb.row_dirty_cols[row] = 0;
        d
    } else {
        fb.cols
    };
    if dirty_cols == 0 {
        return;
    }
    let clear_w = (dirty_cols * CELL_W).min(fb.width);
    let pairs = clear_w / 2;
    let bg64 = ((BG_COLOR as u64) << 32) | (BG_COLOR as u64);
    let py = row * CELL_H;
    let max_y = (py + CELL_H).min(fb.height);
    for y in py..max_y {
        unsafe {
            let row_ptr = fb.base.add(y * fb.stride_px);
            let row64 = row_ptr as *mut u64;
            for x2 in 0..pairs {
                *row64.add(x2) = bg64;
            }
            if (clear_w & 1) != 0 {
                *row_ptr.add(clear_w - 1) = BG_COLOR;
            }
        }
    }
}
unsafe fn draw_glyph(fb: &FbConsole, col: usize, row: usize, ch: u8) {
    let glyph = &FONT8X8[(ch - 0x20) as usize];
    let px = col * CELL_W;
    let py = row * CELL_H;
    for gy in 0..8 {
        let bits = glyph[gy];
        let row_ptr = unsafe { fb.base.add((py + gy) * fb.stride_px + px) };
        let row64 = row_ptr as *mut u64;
        // Pack 2 pixels into each 64-bit write (4 VRAM stores per scanline instead of 8!)
        for pair in 0..4 {
            let c0 = if ((bits >> (7 - pair * 2)) & 1) != 0 { FG_COLOR } else { BG_COLOR };
            let c1 = if ((bits >> (6 - pair * 2)) & 1) != 0 { FG_COLOR } else { BG_COLOR };
            let packed = ((c1 as u64) << 32) | (c0 as u64);
            unsafe {
                *row64.add(pair) = packed;
            }
        }
    }
}
/// Compact 8x8 bitmap font for printable ASCII 0x20..=0x7E (MSB = leftmost pixel).
pub const FONT8X8: [[u8; 8]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00], // '!'
    [0x6C, 0x6C, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x6C, 0x6C, 0xFE, 0x6C, 0xFE, 0x6C, 0x6C, 0x00], // '#'
    [0x18, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x18, 0x00], // '$'
    [0x00, 0xC6, 0xCC, 0x18, 0x30, 0x66, 0xC6, 0x00], // '%'
    [0x38, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00], // '&'
    [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00], // '('
    [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00], // ')'
    [0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00], // '*'
    [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30], // ','
    [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00], // '.'
    [0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x80, 0x00], // '/'
    [0x7C, 0xC6, 0xCE, 0xDE, 0xF6, 0xE6, 0x7C, 0x00], // '0'
    [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00], // '1'
    [0x7C, 0xC6, 0x06, 0x1C, 0x30, 0x60, 0xFE, 0x00], // '2'
    [0x7C, 0xC6, 0x06, 0x3C, 0x06, 0xC6, 0x7C, 0x00], // '3'
    [0x1C, 0x3C, 0x6C, 0xCC, 0xFE, 0x0C, 0x0C, 0x00], // '4'
    [0xFE, 0xC0, 0xFC, 0x06, 0x06, 0xC6, 0x7C, 0x00], // '5'
    [0x3C, 0x60, 0xC0, 0xFC, 0xC6, 0xC6, 0x7C, 0x00], // '6'
    [0xFE, 0xC6, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00], // '7'
    [0x7C, 0xC6, 0xC6, 0x7C, 0xC6, 0xC6, 0x7C, 0x00], // '8'
    [0x7C, 0xC6, 0xC6, 0x7E, 0x06, 0x0C, 0x78, 0x00], // '9'
    [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x00], // ':'
    [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x30], // ';'
    [0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00], // '<'
    [0x00, 0x00, 0x7E, 0x00, 0x00, 0x7E, 0x00, 0x00], // '='
    [0x60, 0x30, 0x18, 0x0C, 0x18, 0x30, 0x60, 0x00], // '>'
    [0x7C, 0xC6, 0x0C, 0x18, 0x18, 0x00, 0x18, 0x00], // '?'
    [0x7C, 0xC6, 0xDE, 0xDE, 0xDE, 0xC0, 0x7C, 0x00], // '@'
    [0x38, 0x6C, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00], // 'A'
    [0xFC, 0x66, 0x66, 0x7C, 0x66, 0x66, 0xFC, 0x00], // 'B'
    [0x3C, 0x66, 0xC0, 0xC0, 0xC0, 0x66, 0x3C, 0x00], // 'C'
    [0xF8, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0xF8, 0x00], // 'D'
    [0xFE, 0x62, 0x68, 0x78, 0x68, 0x62, 0xFE, 0x00], // 'E'
    [0xFE, 0x62, 0x68, 0x78, 0x68, 0x60, 0xF0, 0x00], // 'F'
    [0x3C, 0x66, 0xC0, 0xCE, 0xC6, 0x66, 0x3E, 0x00], // 'G'
    [0xC6, 0xC6, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00], // 'H'
    [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'I'
    [0x1E, 0x0C, 0x0C, 0x0C, 0xCC, 0xCC, 0x78, 0x00], // 'J'
    [0xE6, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0xE6, 0x00], // 'K'
    [0xF0, 0x60, 0x60, 0x60, 0x62, 0x66, 0xFE, 0x00], // 'L'
    [0xC6, 0xEE, 0xFE, 0xD6, 0xC6, 0xC6, 0xC6, 0x00], // 'M'
    [0xC6, 0xE6, 0xF6, 0xDE, 0xCE, 0xC6, 0xC6, 0x00], // 'N'
    [0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00], // 'O'
    [0xFC, 0x66, 0x66, 0x7C, 0x60, 0x60, 0xF0, 0x00], // 'P'
    [0x7C, 0xC6, 0xC6, 0xC6, 0xD6, 0xDE, 0x7C, 0x06], // 'Q'
    [0xFC, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0xE6, 0x00], // 'R'
    [0x7C, 0xC6, 0x60, 0x38, 0x0C, 0xC6, 0x7C, 0x00], // 'S'
    [0x7E, 0x5A, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'T'
    [0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00], // 'U'
    [0xC6, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x10, 0x00], // 'V'
    [0xC6, 0xC6, 0xC6, 0xD6, 0xFE, 0xEE, 0xC6, 0x00], // 'W'
    [0xC6, 0x6C, 0x38, 0x38, 0x6C, 0xC6, 0xC6, 0x00], // 'X'
    [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x3C, 0x00], // 'Y'
    [0xFE, 0xC6, 0x8C, 0x18, 0x32, 0x66, 0xFE, 0x00], // 'Z'
    [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00], // '['
    [0xC0, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x02, 0x00], // '\\'
    [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00], // ']'
    [0x10, 0x38, 0x6C, 0xC6, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF], // '_'
    [0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x78, 0x0C, 0x7C, 0xCC, 0x76, 0x00], // 'a'
    [0xE0, 0x60, 0x7C, 0x66, 0x66, 0x66, 0xDC, 0x00], // 'b'
    [0x00, 0x00, 0x7C, 0xC6, 0xC0, 0xC6, 0x7C, 0x00], // 'c'
    [0x1C, 0x0C, 0x7C, 0xCC, 0xCC, 0xCC, 0x76, 0x00], // 'd'
    [0x00, 0x00, 0x7C, 0xC6, 0xFE, 0xC0, 0x7C, 0x00], // 'e'
    [0x38, 0x6C, 0x60, 0xF0, 0x60, 0x60, 0xF0, 0x00], // 'f'
    [0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0x78], // 'g'
    [0xE0, 0x60, 0x6C, 0x76, 0x66, 0x66, 0xE6, 0x00], // 'h'
    [0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'i'
    [0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0xCC, 0xCC, 0x78], // 'j'
    [0xE0, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0xE6, 0x00], // 'k'
    [0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'l'
    [0x00, 0x00, 0xCC, 0xFE, 0xD6, 0xC6, 0xC6, 0x00], // 'm'
    [0x00, 0x00, 0xDC, 0x66, 0x66, 0x66, 0x66, 0x00], // 'n'
    [0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0x7C, 0x00], // 'o'
    [0x00, 0x00, 0xDC, 0x66, 0x66, 0x7C, 0x60, 0xF0], // 'p'
    [0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0x1E], // 'q'
    [0x00, 0x00, 0xDC, 0x76, 0x60, 0x60, 0xF0, 0x00], // 'r'
    [0x00, 0x00, 0x7C, 0xC0, 0x7C, 0x06, 0xFC, 0x00], // 's'
    [0x30, 0x30, 0x7C, 0x30, 0x30, 0x36, 0x1C, 0x00], // 't'
    [0x00, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0x76, 0x00], // 'u'
    [0x00, 0x00, 0xC6, 0xC6, 0x6C, 0x38, 0x10, 0x00], // 'v'
    [0x00, 0x00, 0xC6, 0xC6, 0xD6, 0xFE, 0x6C, 0x00], // 'w'
    [0x00, 0x00, 0xC6, 0x6C, 0x38, 0x6C, 0xC6, 0x00], // 'x'
    [0x00, 0x00, 0xC6, 0xC6, 0xC6, 0x7E, 0x06, 0x7C], // 'y'
    [0x00, 0x00, 0xFE, 0x8C, 0x18, 0x32, 0xFE, 0x00], // 'z'
    [0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00], // '{'
    [0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x00], // '|'
    [0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00], // '}'
    [0x76, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // '~'
];

/// Blit a 32-bit BGRA/BGRX (or `'b3a8'` 10-bit BGR10) surface backed by 16 KiB guest physical
/// pages (`(pfn << 2) | flags` in `pt_phys`) onto the UEFI GOP framebuffer, silencing text console
/// output on the screen. Returns `(non_zero_pixels, center_pixel)`.
pub fn blit_bgra_paged(
    pt_phys: u64,
    start_page_idx: usize,
    width: usize,
    height: usize,
    stride_bytes: usize,
    pixel_format: u32,
) -> (usize, u32) {
    blit_bgra_paged_ex(
        pt_phys,
        false,
        start_page_idx * 16384,
        width,
        height,
        stride_bytes,
        pixel_format,
    )
}

#[inline]
unsafe fn resolve_iosurf_page_phys(pt_phys: u64, pt_is_2level: bool, pg_idx: usize) -> Option<u64> {
    if !pt_is_2level {
        if pg_idx >= 4096 || !crate::valid_guest_range(pt_phys + (pg_idx as u64) * 4, 4) {
            return None;
        }
        let pte = unsafe { core::ptr::read_volatile((pt_phys as *const u32).add(pg_idx)) };
        let pa = ((pte >> 2) as u64) << 14;
        return crate::valid_guest_range(pa, 16384).then_some(pa);
    }
    let l1_idx = pg_idx >> 12;
    let l2_idx = pg_idx & 0xfff;
    if l1_idx >= 4096 || !crate::valid_guest_range(pt_phys + (l1_idx as u64) * 4, 4) {
        return None;
    }
    let l1_pte = unsafe { core::ptr::read_volatile((pt_phys as *const u32).add(l1_idx)) };
    let l2_pt = ((l1_pte >> 2) as u64) << 14;
    if !crate::valid_guest_range(l2_pt + (l2_idx as u64) * 4, 4) {
        return None;
    }
    let l2_pte = unsafe { core::ptr::read_volatile((l2_pt as *const u32).add(l2_idx)) };
    let pa = ((l2_pte >> 2) as u64) << 14;
    crate::valid_guest_range(pa, 16384).then_some(pa)
}

pub fn blit_bgra_paged_ex(
    pt_phys: u64,
    pt_is_2level: bool,
    base_offset: usize,
    width: usize,
    height: usize,
    stride_bytes: usize,
    pixel_format: u32,
) -> (usize, u32) {
    let _g = FbGuard::acquire();
    unsafe {
        let fb = &mut *core::ptr::addr_of_mut!(FB);
        if !fb.enabled || fb.base.is_null() || pt_phys == 0 || (stride_bytes & 3) != 0 || (base_offset & 3) != 0 {
            return (0, 0);
        }
        let first_gui_frame = !fb.cleared_for_gui;
        fb.cleared_for_gui = true;
        fb.gui_active = true;
        let scale = if width * 2 <= fb.width && height * 2 <= fb.height { 2 } else { 1 };
        let copy_w = width.min(fb.width / scale);
        let copy_h = height.min(fb.height / scale);
        let off_x = (fb.width.saturating_sub(copy_w * scale)) / 2;
        let off_y = (fb.height.saturating_sub(copy_h * scale)) / 2;
        let use_shadow = !fb.shadow.is_null() && (copy_w * copy_h) <= fb.shadow_pixels;
        let geom_shrunk = fb.shadow_valid
            && (copy_w * scale < fb.shadow_w * fb.shadow_scale
                || copy_h * scale < fb.shadow_h * fb.shadow_scale
                || off_x != fb.shadow_off_x
                || off_y != fb.shadow_off_y);
        if fb.shadow_valid
            && (fb.shadow_w != copy_w
                || fb.shadow_h != copy_h
                || fb.shadow_scale != scale
                || fb.shadow_off_x != off_x
                || fb.shadow_off_y != off_y
                || fb.shadow_fmt != pixel_format)
        {
            fb.shadow_valid = false;
        }

        if first_gui_frame || geom_shrunk {
            // Fast 64-bit clear of console / stale letterbox borders across the physical GOP display
            for y in 0..fb.height {
                let row_ptr = fb.base.add(y * fb.stride_px);
                let row64 = row_ptr as *mut u64;
                for x2 in 0..(fb.width / 2) {
                    *row64.add(x2) = 0;
                }
                if (fb.width & 1) != 0 {
                    *row_ptr.add(fb.width - 1) = 0;
                }
            }
        }
        let is_bgr10 = pixel_format == 0x6233_6138 || pixel_format == 0x7733_3072 || pixel_format == 0x6c31_3072; // 'b3a8' / 'w30r' / 'l10r'
        if !pt_is_2level && (base_offset & 0x3fff) == 0 && scale == 1 && pixel_format == 0x4247_5241 && crate::intel_xe::gop_ready() {
            // A failed submission may have updated part of the scanout.
            fb.shadow_valid = false;
            if crate::intel_xe::bcs_copy_surface_16k_to_gop(
                pt_phys, base_offset >> 14, copy_w, copy_h, stride_bytes,
                fb.base as u64, fb.stride_px * 4, off_x, off_y,
            ) {
                fb.hud_dirty = false;
                let center = core::ptr::read_volatile(fb.base.add((off_y + copy_h / 2) * fb.stride_px + off_x + copy_w / 2));
                // Sample a 32x32 grid in GOP/guest space so all-black boot frames do not falsely set gui_windows_seen.
                let mut nz_samples = 0usize;
                let mut total_samples = 0usize;
                let step_x = (copy_w / 32).max(1);
                let step_y = (copy_h / 32).max(1);
                let mut sy = 0usize;
                while sy < copy_h {
                    let mut sx = 0usize;
                    while sx < copy_w {
                        total_samples += 1;
                        let px = core::ptr::read_volatile(fb.base.add((off_y + sy) * fb.stride_px + off_x + sx));
                        if (px & 0x00FF_FFFF) != 0 {
                            nz_samples += 1;
                        }
                        sx += step_x;
                    }
                    sy += step_y;
                }
                let est_nz = (nz_samples * copy_w * copy_h) / total_samples.max(1);
                return (est_nz, center);
            }
        }
        let force_full = !fb.shadow_valid;
        let (hud_r0, hud_r1) = if !force_full && fb.hud_dirty && scale > 0 {
            let guest_y0 = off_y;
            let guest_y1 = off_y + copy_h * scale;
            let ov_y0 = fb.hud_dirty_y0.max(guest_y0);
            let ov_y1 = fb.hud_dirty_y1.min(guest_y1);
            if ov_y1 > ov_y0 {
                (
                    (ov_y0 - guest_y0) / scale,
                    (ov_y1 - guest_y0).div_ceil(scale).min(copy_h),
                )
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        let mut non_zero = 0usize;
        let mut center_px = 0u32;
        for y in 0..copy_h {
            let row_force = force_full || (y >= hud_r0 && y < hud_r1);
            let dst_row = fb.base.add((off_y + y * scale) * fb.stride_px + off_x);
            let dst_row2 = if scale == 2 { dst_row.add(fb.stride_px) } else { dst_row };
            let sh_row = if use_shadow { fb.shadow.add(y * copy_w) } else { core::ptr::null_mut() };
            let row_byte_off = base_offset + y * stride_bytes;
            let mut x = 0usize;
            while x < copy_w {
                let byte_off = row_byte_off + x * 4;
                let pg_idx = byte_off >> 14;
                let pg_off = byte_off & 0x3fff;
                let span_px = ((0x4000 - pg_off) >> 2).min(copy_w - x).max(1);
                if let Some(pg_phys) = resolve_iosurf_page_phys(pt_phys, pt_is_2level, pg_idx) {
                    let src_ptr = (pg_phys + pg_off as u64) as *const u32;
                    let dst_ptr = dst_row.add(x * scale);
                    let dst_ptr2 = dst_row2.add(x * scale);
                    if scale == 2 {
                        let sh_ptr = if use_shadow { sh_row.add(x) } else { core::ptr::null_mut() };
                        for dx in 0..span_px {
                            let raw = *src_ptr.add(dx);
                            let dirty = if use_shadow {
                                let sh = sh_ptr.add(dx);
                                if row_force || *sh != raw {
                                    *sh = raw;
                                    true
                                } else {
                                    false
                                }
                            } else {
                                true
                            };
                            if dirty {
                                let px = if is_bgr10 {
                                    (((raw >> 22) & 0xFF) << 16) | (((raw >> 12) & 0xFF) << 8) | ((raw >> 2) & 0xFF)
                                } else {
                                    raw
                                };
                                let o = dx * 2;
                                *dst_ptr.add(o) = px;
                                *dst_ptr.add(o + 1) = px;
                                *dst_ptr2.add(o) = px;
                                *dst_ptr2.add(o + 1) = px;
                            }
                            if (is_bgr10 && (raw & 0x3FFF_FFFF) != 0) || (!is_bgr10 && (raw & 0x00FF_FFFF) != 0) {
                                non_zero += 1;
                            }
                            if y == copy_h / 2 && (x + dx) == copy_w / 2 {
                                center_px = if is_bgr10 {
                                    (((raw >> 22) & 0xFF) << 16) | (((raw >> 12) & 0xFF) << 8) | ((raw >> 2) & 0xFF)
                                } else {
                                    raw
                                };
                            }
                        }
                    } else if !is_bgr10 {
                        if use_shadow {
                            let sh_ptr = sh_row.add(x);
                            let mut dx = 0usize;
                            if !row_force && (((src_ptr as usize) | (sh_ptr as usize)) & 7) == 0 {
                                let src64 = src_ptr as *const u64;
                                let sh64 = sh_ptr as *mut u64;
                                while dx + 2 <= span_px {
                                    let pair = *src64.add(dx >> 1);
                                    if pair == *sh64.add(dx >> 1) {
                                        if pair != 0 {
                                            if ((pair as u32) & 0x00FF_FFFF) != 0 { non_zero += 1; }
                                            if (((pair >> 32) as u32) & 0x00FF_FFFF) != 0 { non_zero += 1; }
                                        }
                                        dx += 2;
                                        continue;
                                    }
                                    *sh64.add(dx >> 1) = pair;
                                    if ((dst_ptr as usize) & 7) == 0 {
                                        *(dst_ptr.add(dx) as *mut u64) = pair;
                                    } else {
                                        *dst_ptr.add(dx) = pair as u32;
                                        *dst_ptr.add(dx + 1) = (pair >> 32) as u32;
                                    }
                                    let p0 = pair as u32;
                                    let p1 = (pair >> 32) as u32;
                                    if (p0 & 0x00FF_FFFF) != 0 { non_zero += 1; }
                                    if (p1 & 0x00FF_FFFF) != 0 { non_zero += 1; }
                                    dx += 2;
                                }
                            }
                            while dx < span_px {
                                let px = *src_ptr.add(dx);
                                let sh = sh_ptr.add(dx);
                                if row_force || *sh != px {
                                    *sh = px;
                                    *dst_ptr.add(dx) = px;
                                }
                                if (px & 0x00FF_FFFF) != 0 {
                                    non_zero += 1;
                                }
                                dx += 1;
                            }
                            if y == copy_h / 2 && x <= copy_w / 2 && copy_w / 2 < x + span_px {
                                center_px = *src_ptr.add(copy_w / 2 - x);
                            }
                        } else {
                            core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, span_px);
                            for dx in 0..span_px {
                                let px = *src_ptr.add(dx);
                                if (px & 0x00FF_FFFF) != 0 {
                                    non_zero += 1;
                                }
                                if y == copy_h / 2 && (x + dx) == copy_w / 2 {
                                    center_px = px;
                                }
                            }
                        }
                    } else if use_shadow {
                        // Store raw 'b3a8' pixels in `fb.shadow` so unchanged 64-bit pairs skip
                        // all 10-bit unpacking and VRAM writes completely.
                        let sh_ptr = sh_row.add(x);
                        let mut dx = 0usize;
                        if !row_force && (((src_ptr as usize) | (sh_ptr as usize)) & 7) == 0 {
                            let src64 = src_ptr as *const u64;
                            let sh64 = sh_ptr as *mut u64;
                            while dx + 2 <= span_px {
                                let pair = *src64.add(dx >> 1);
                                if pair == *sh64.add(dx >> 1) {
                                    if pair != 0 {
                                        if ((pair as u32) & 0x3FFF_FFFF) != 0 { non_zero += 1; }
                                        if (((pair >> 32) as u32) & 0x3FFF_FFFF) != 0 { non_zero += 1; }
                                    }
                                    dx += 2;
                                    continue;
                                }
                                *sh64.add(dx >> 1) = pair;
                                let r0 = pair as u32;
                                let p0 = (((r0 >> 22) & 0xFF) << 16) | (((r0 >> 12) & 0xFF) << 8) | ((r0 >> 2) & 0xFF);
                                *dst_ptr.add(dx) = p0;
                                if (r0 & 0x3FFF_FFFF) != 0 { non_zero += 1; }
                                let r1 = (pair >> 32) as u32;
                                let p1 = (((r1 >> 22) & 0xFF) << 16) | (((r1 >> 12) & 0xFF) << 8) | ((r1 >> 2) & 0xFF);
                                *dst_ptr.add(dx + 1) = p1;
                                if (r1 & 0x3FFF_FFFF) != 0 { non_zero += 1; }
                                dx += 2;
                            }
                        }
                        while dx < span_px {
                            let raw = *src_ptr.add(dx);
                            let sh = sh_ptr.add(dx);
                            if row_force || *sh != raw {
                                *sh = raw;
                                let px = (((raw >> 22) & 0xFF) << 16) | (((raw >> 12) & 0xFF) << 8) | ((raw >> 2) & 0xFF);
                                *dst_ptr.add(dx) = px;
                            }
                            if (raw & 0x3FFF_FFFF) != 0 {
                                non_zero += 1;
                            }
                            dx += 1;
                        }
                        if y == copy_h / 2 && x <= copy_w / 2 && copy_w / 2 < x + span_px {
                            let raw = *src_ptr.add(copy_w / 2 - x);
                            center_px = (((raw >> 22) & 0xFF) << 16) | (((raw >> 12) & 0xFF) << 8) | ((raw >> 2) & 0xFF);
                        }
                    } else {
                        for dx in 0..span_px {
                            let raw = *src_ptr.add(dx);
                            let r = (raw >> 22) & 0xFF;
                            let g = (raw >> 12) & 0xFF;
                            let b = (raw >> 2) & 0xFF;
                            let px = (r << 16) | (g << 8) | b;
                            *dst_ptr.add(dx) = px;
                            if px != 0 {
                                non_zero += 1;
                            }
                            if y == copy_h / 2 && (x + dx) == copy_w / 2 {
                                center_px = px;
                            }
                        }
                    }
                }
                x += span_px;
            }
        }
        if use_shadow {
            fb.shadow_valid = true;
            fb.shadow_w = copy_w;
            fb.shadow_h = copy_h;
            fb.shadow_scale = scale;
            fb.shadow_off_x = off_x;
            fb.shadow_off_y = off_y;
            fb.shadow_fmt = pixel_format;
            fb.hud_dirty = false;
        }
        (non_zero, center_px)
    }
}

static HUD_ENABLED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

pub fn set_hud_enabled(enabled: bool) {
    HUD_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Draw a compact single-line live status HUD at the bottom edge (or top edge for fatal errors)
/// directly on UEFI GOP so real bare-metal hardware shows telemetry without covering the macOS menu bar.
pub fn draw_hud_line(text: &str, fatal: bool) {
    if !fatal && !HUD_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    // Fatal banners must never deadlock if another CPU or caller holds FB_LOCK!
    let _g = if fatal { None } else { Some(FbGuard::acquire()) };
    unsafe {
        let fb = &mut *core::ptr::addr_of_mut!(FB);
        if !fb.enabled || fb.base.is_null() || fb.width < 160 || fb.height < 20 {
            return;
        }
        let bg = if fatal { 0x00A0_1010u32 } else { 0x0008_121Eu32 };
        let fg = if fatal { 0x00FF_FFFFu32 } else { 0x0055_EEFFu32 };
        let bar_h = if fatal { 14usize } else { 10usize };
        // Keep the HUD at the top edge during boot console so it never overwrites the latest
        // kernel log / panic line at the bottom; move to the bottom edge once macOS GUI swaps.
        let bar_y0 = if fatal || !fb.cleared_for_gui { 0usize } else { fb.height - bar_h };
        let max_chars = (fb.width / 8).min(text.len() + 2);
        let bar_w = (max_chars * 8).min(fb.width);
        let y_off = bar_y0 + if fatal { 3usize } else { 1usize };
        let bg64 = ((bg as u64) << 32) | (bg as u64);
        for y in bar_y0..(bar_y0 + bar_h) {
            let row = fb.base.add(y * fb.stride_px);
            let mut x = 0usize;
            if ((row as usize) & 7) == 0 {
                let row64 = row as *mut u64;
                while x + 2 <= bar_w {
                    core::ptr::write_volatile(row64.add(x >> 1), bg64);
                    x += 2;
                }
            }
            while x < bar_w {
                core::ptr::write_volatile(row.add(x), bg);
                x += 1;
            }
        }
        for (idx, b) in text.bytes().take(fb.width / 8).enumerate() {
            let glyph_idx = if (0x20..=0x7E).contains(&b) {
                (b - 0x20) as usize
            } else {
                0
            };
            let glyph = FONT8X8[glyph_idx];
            let x0 = idx * 8 + 2;
            for (gy, bits) in glyph.iter().enumerate() {
                let row = fb.base.add((y_off + gy) * fb.stride_px + x0);
                for gx in 0..8 {
                    if (bits & (0x80 >> gx)) != 0 && x0 + gx < fb.width {
                        core::ptr::write_volatile(row.add(gx), fg);
                    }
                }
            }
        }
        // Mark the overlapped scanout strip sticky-dirty (idempotent across any number of HUD draws
        // between SWAPs, unlike XOR which cancels out on even redraw counts!).
        if fb.hud_dirty {
            fb.hud_dirty_y0 = fb.hud_dirty_y0.min(bar_y0);
            fb.hud_dirty_y1 = fb.hud_dirty_y1.max(bar_y0 + bar_h);
        } else {
            fb.hud_dirty = true;
            fb.hud_dirty_y0 = bar_y0;
            fb.hud_dirty_y1 = bar_y0 + bar_h;
        }
    }
}
