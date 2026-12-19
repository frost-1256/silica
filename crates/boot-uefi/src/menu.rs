//! Modern GOP Pixel-Drawn UEFI Firmware & Boot Manager UI for Silica.
//!
//! Renders a crisp dark-mode graphical interface directly to the UEFI GOP 32-bit
//! linear framebuffer (with smooth gradient backdrop, geometric Silica crystal emblem,
//! rounded cards, glowing selection border, toggle badges, and animated countdown bar).

use core::ffi::c_void;
use monitor::fb::FONT8X8;

pub type EfiStatus = usize;
pub const EFI_SUCCESS: EfiStatus = 0;

#[repr(C)]
pub struct EfiInputKey {
    pub scan_code: u16,
    pub unicode_char: u16,
}

#[repr(C)]
pub struct SimpleTextInputProtocol {
    pub reset: extern "efiapi" fn(*mut Self, bool) -> EfiStatus,
    pub read_key_stroke: extern "efiapi" fn(*mut Self, *mut EfiInputKey) -> EfiStatus,
    pub wait_for_key: *const c_void,
}

#[repr(C)]
pub struct SimpleTextOutputProtocol {
    pub reset: extern "efiapi" fn(*mut Self, bool) -> EfiStatus,
    pub output_string: extern "efiapi" fn(*mut Self, *const u16) -> EfiStatus,
    pub test_string: extern "efiapi" fn(*mut Self, *const u16) -> EfiStatus,
    pub query_mode: extern "efiapi" fn(*mut Self, usize, *mut usize, *mut usize) -> EfiStatus,
    pub set_mode: extern "efiapi" fn(*mut Self, usize) -> EfiStatus,
    pub set_attribute: extern "efiapi" fn(*mut Self, usize) -> EfiStatus,
    pub clear_screen: extern "efiapi" fn(*mut Self) -> EfiStatus,
    pub set_cursor_position: extern "efiapi" fn(*mut Self, usize, usize) -> EfiStatus,
    pub enable_cursor: extern "efiapi" fn(*mut Self, bool) -> EfiStatus,
}

// Modern dark theme palette (0x00RRGGBB)
const COL_BG_TOP: u32 = 0x000A_0E1A;
const COL_BG_BOT: u32 = 0x0013_1C31;
const COL_HEADER: u32 = 0x000F_172A;
const COL_DIVIDER: u32 = 0x001E_293B;
const COL_CARD: u32 = 0x0016_2036;
const COL_CARD_BORDER: u32 = 0x0026_3652;
const COL_CARD_SEL: u32 = 0x001C_2E4A;
const COL_ACCENT: u32 = 0x0038_BDF8;     // Sky cyan
const COL_ACCENT_DIM: u32 = 0x000E_A5E9; // Deep cyan
const COL_TEXT: u32 = 0x00F8_FAFC;       // Crisp white
const COL_MUTED: u32 = 0x0094_A3B8;      // Slate gray
const COL_BADGE_BG: u32 = 0x001E_293B;
const COL_BADGE_ON: u32 = 0x0010_B981;   // Emerald
const COL_BADGE_WARN: u32 = 0x00F5_9E0B; // Amber
const COL_TRACK: u32 = 0x001E_293B;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BootAction {
    Linux,
    MacOs,
    WindowsArm64,
    GpuFastTest,
    Reboot,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SaveStatus {
    pub esp: bool,
    pub nvram: bool,
}

impl SaveStatus {
    pub fn label(&self) -> &'static str {
        match (self.esp, self.nvram) {
            (true, true) => "Saved to ESP + NVRAM",
            (true, false) => "Saved to ESP (setup.cfg)",
            (false, true) => "Saved to UEFI NVRAM",
            (false, false) => "Save failed (read-only)",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DefaultOs {
    Linux,
    MacOs,
    WindowsArm64,
}

impl DefaultOs {
    pub fn label(self) -> &'static str {
        match self {
            DefaultOs::Linux => "ARM64 Linux",
            DefaultOs::MacOs => "macOS 15.5",
            DefaultOs::WindowsArm64 => "Windows ARM64",
        }
    }
    pub fn key(self) -> &'static str {
        match self {
            DefaultOs::Linux => "linux",
            DefaultOs::MacOs => "macos",
            DefaultOs::WindowsArm64 => "woa",
        }
    }
    pub fn next(self) -> Self {
        match self {
            DefaultOs::Linux => DefaultOs::MacOs,
            DefaultOs::MacOs => DefaultOs::WindowsArm64,
            DefaultOs::WindowsArm64 => DefaultOs::Linux,
        }
    }
    pub fn boot_action(self) -> BootAction {
        match self {
            DefaultOs::Linux => BootAction::Linux,
            DefaultOs::MacOs => BootAction::MacOs,
            DefaultOs::WindowsArm64 => BootAction::WindowsArm64,
        }
    }
    pub fn boot_sel(self) -> usize {
        match self {
            DefaultOs::Linux => 0,
            DefaultOs::MacOs => 1,
            DefaultOs::WindowsArm64 => 2,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct BootSettings {
    pub default_os: DefaultOs,
    pub boot_timeout_sec: u8,   // 0 = Off (stay in menu), 3, 5, 10
    pub linux_ram_mb: usize,    // 512, 1024, 2048, 3072, 4096
    pub smp_cores: u8,          // 0 = Auto (All), 1, 2, 4
    pub cpu_profile: u8,        // 0=Apple M1, 1=Apple M4, 2=Cortex-A76, 3=Neoverse N2, 4=Snapdragon X
    pub host_name: [u8; 32],    // Optional custom ASCII Host/Model display name (DTB /model)
    pub host_name_len: u8,      // 0 = use preset label
    pub cpu_name: [u8; 32],     // Optional custom ASCII CPU display name (fastfetch CPU:)
    pub cpu_name_len: u8,       // 0 = use preset label
    pub show_hud: bool,         // true = show [Silica] HUD bar
    pub xe2_hw: bool,           // true = Intel Xe2 HW accel (macOS), false = SW only
    pub linux_fb_console: bool, // true = tty0 + ttyAMA0, false = ttyAMA0 only
    pub linux_kpti_off: bool,   // true = kpti=off (fast)
    pub linux_direct_sh: bool,  // false = /init (full Alpine), true = /bin/sh
    pub linux_loglevel: u8,     // 0 = Normal, 1 = Quiet, 2 = Debug
}

impl BootSettings {
    pub const fn default_settings() -> Self {
        Self {
            default_os: DefaultOs::Linux,
            boot_timeout_sec: 3,
            linux_ram_mb: 1024,
            smp_cores: 0,
            cpu_profile: 0,
            host_name: [0; 32],
            host_name_len: 0,
            cpu_name: [0; 32],
            cpu_name_len: 0,
            show_hud: true,
            xe2_hw: true,
            linux_fb_console: true,
            linux_kpti_off: true,
            linux_direct_sh: false,
            linux_loglevel: 0,
        }
    }

    pub fn cpu_preset_label(&self) -> &'static str {
        match self.cpu_profile {
            1 => "Apple M4",
            2 => "Cortex-A76",
            3 => "Neoverse N2",
            4 => "Snapdragon X",
            _ => "Apple M1",
        }
    }

    pub fn host_name_str(&self) -> &str {
        let n = (self.host_name_len as usize).min(24);
        if n > 0 {
            if let Ok(s) = core::str::from_utf8(&self.host_name[..n]) {
                return s;
            }
        }
        self.cpu_preset_label()
    }

    pub fn set_host_name(&mut self, s: &str) {
        let b = s.as_bytes();
        let mut n = 0usize;
        self.host_name = [0; 32];
        for &ch in b {
            if n >= 24 {
                break;
            }
            if (0x20..=0x7E).contains(&ch) {
                self.host_name[n] = ch;
                n += 1;
            }
        }
        self.host_name_len = n as u8;
    }

    pub fn cpu_name_str(&self) -> &str {
        let n = (self.cpu_name_len as usize).min(24);
        if n > 0 {
            if let Ok(s) = core::str::from_utf8(&self.cpu_name[..n]) {
                return s;
            }
        }
        self.cpu_preset_label()
    }

    pub fn set_cpu_name(&mut self, s: &str) {
        let b = s.as_bytes();
        let mut n = 0usize;
        self.cpu_name = [0; 32];
        for &ch in b {
            if n >= 24 {
                break;
            }
            if (0x20..=0x7E).contains(&ch) {
                self.cpu_name[n] = ch;
                n += 1;
            }
        }
        self.cpu_name_len = n as u8;
    }

    pub fn serialize<'a>(&self, buf: &'a mut [u8; 384]) -> &'a [u8] {
        let mut pos = 0usize;
        let mut push = |s: &str| {
            let b = s.as_bytes();
            let n = b.len().min(buf.len().saturating_sub(pos));
            buf[pos..pos + n].copy_from_slice(&b[..n]);
            pos += n;
        };
        push("# Silica UEFI Setup\n");
        push("default_os=");
        push(self.default_os.key());
        push("\ntimeout=");
        push(match self.boot_timeout_sec {
            0 => "0\n",
            5 => "5\n",
            10 => "10\n",
            _ => "3\n",
        });
        push("ram_mb=");
        push(match self.linux_ram_mb {
            512 => "512\n",
            2048 => "2048\n",
            3072 => "3072\n",
            4096 => "4096\n",
            _ => "1024\n",
        });
        push("smp=");
        push(match self.smp_cores {
            1 => "1\n",
            2 => "2\n",
            4 => "4\n",
            _ => "0\n",
        });
        push("cpu_id=");
        push(match self.cpu_profile {
            1 => "1\n",
            2 => "2\n",
            3 => "3\n",
            4 => "4\n",
            _ => "0\n",
        });
        if self.host_name_len > 0 {
            push("host_name=");
            push(self.host_name_str());
            push("\n");
        }
        if self.cpu_name_len > 0 {
            push("cpu_name=");
            push(self.cpu_name_str());
            push("\n");
        }
        push("hud=");
        push(if self.show_hud { "1\n" } else { "0\n" });
        push("xe2_hw=");
        push(if self.xe2_hw { "1\n" } else { "0\n" });
        push("fb_con=");
        push(if self.linux_fb_console { "1\n" } else { "0\n" });
        push("kpti_off=");
        push(if self.linux_kpti_off { "1\n" } else { "0\n" });
        push("direct_sh=");
        push(if self.linux_direct_sh { "1\n" } else { "0\n" });
        push("loglevel=");
        push(match self.linux_loglevel {
            1 => "1\n",
            2 => "2\n",
            _ => "0\n",
        });
        &buf[..pos]
    }

    pub fn parse(data: &[u8]) -> Option<Self> {
        let text = core::str::from_utf8(data).ok()?;
        if !text.contains("default_os=") && !text.contains("ram_mb=") && !text.contains("linux_ram_mb=") {
            return None;
        }
        let mut s = Self::default_settings();
        for raw_line in text.split('\n') {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let k = k.trim();
            let v = v.trim();
            match k {
                "default_os" => {
                    s.default_os = match v {
                        "macos" => DefaultOs::MacOs,
                        "woa" => DefaultOs::WindowsArm64,
                        _ => DefaultOs::Linux,
                    };
                }
                "timeout" => {
                    s.boot_timeout_sec = match v {
                        "0" => 0,
                        "5" => 5,
                        "10" => 10,
                        _ => 3,
                    };
                }
                "ram_mb" | "linux_ram_mb" => {
                    s.linux_ram_mb = match v {
                        "512" => 512,
                        "2048" => 2048,
                        "3072" => 3072,
                        "4096" => 4096,
                        _ => 1024,
                    };
                }
                "smp" => {
                    s.smp_cores = match v {
                        "1" => 1,
                        "2" => 2,
                        "4" => 4,
                        _ => 0,
                    };
                }
                "cpu_id" => {
                    s.cpu_profile = match v {
                        "1" => 1,
                        "2" => 2,
                        "3" => 3,
                        "4" => 4,
                        _ => 0,
                    };
                }
                "host_name" => {
                    s.set_host_name(v);
                }
                "cpu_name" => {
                    s.set_cpu_name(v);
                }
                "hud" => s.show_hud = v != "0" && v != "false",
                "xe2_hw" => s.xe2_hw = v != "0" && v != "false",
                "fb_con" | "linux_fb_console" => s.linux_fb_console = v != "0" && v != "false",
                "kpti_off" | "linux_kpti_off" => s.linux_kpti_off = v != "0" && v != "false",
                "direct_sh" | "linux_direct_sh" => s.linux_direct_sh = v == "1" || v == "true",
                "loglevel" => {
                    s.linux_loglevel = match v {
                        "1" => 1,
                        "2" => 2,
                        _ => 0,
                    };
                }
                _ => {}
            }
        }
        Some(s)
    }

    pub fn format_linux_cmdline<'a>(&self, buf: &'a mut [u8; 256]) -> &'a str {
        let mut pos = 0usize;
        let mut push = |s: &str| {
            let b = s.as_bytes();
            let n = b.len().min(buf.len().saturating_sub(pos));
            buf[pos..pos + n].copy_from_slice(&b[..n]);
            pos += n;
        };
        if self.linux_fb_console {
            push("console=tty0 console=ttyAMA0 ");
        } else {
            push("console=ttyAMA0 ");
        }
        push("earlycon=pl011,0x09000000 ");
        if self.linux_kpti_off {
            push("kpti=off ");
        }
        match self.linux_loglevel {
            1 => push("quiet "),
            2 => push("loglevel=7 debug "),
            _ => {}
        }
        if self.linux_direct_sh {
            push("rdinit=/bin/sh");
        } else {
            push("rdinit=/init");
        }
        core::str::from_utf8(&buf[..pos]).unwrap_or("console=ttyAMA0 kpti=off rdinit=/init")
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MenuPage {
    Main,
    BootManager,
    Setup,
}

/// Direct 32-bit UEFI GOP pixel canvas.
struct GopCanvas {
    base: *mut u32,
    w: usize,
    h: usize,
    stride: usize, // in pixels
}

impl GopCanvas {
    fn new(base_addr: u64, w: u32, h: u32, row_bytes: u32) -> Option<Self> {
        if base_addr == 0 || w < 320 || h < 240 || row_bytes < w * 4 {
            return None;
        }
        Some(Self {
            base: base_addr as *mut u32,
            w: w as usize,
            h: h as usize,
            stride: (row_bytes / 4) as usize,
        })
    }

    #[inline]
    unsafe fn put_px(&self, x: usize, y: usize, col: u32) {
        if x < self.w && y < self.h {
            core::ptr::write_volatile(self.base.add(y * self.stride + x), col);
        }
    }

    unsafe fn fill_rect(&self, x0: usize, y0: usize, w: usize, h: usize, col: u32) {
        let x1 = x0.saturating_add(w).min(self.w);
        let y1 = y0.saturating_add(h).min(self.h);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let col64 = ((col as u64) << 32) | (col as u64);
        for y in y0..y1 {
            let row = self.base.add(y * self.stride);
            let mut x = x0;
            if (x & 1) != 0 && x < x1 {
                core::ptr::write_volatile(row.add(x), col);
                x += 1;
            }
            let row64 = row as *mut u64;
            while x + 2 <= x1 {
                core::ptr::write_volatile(row64.add(x >> 1), col64);
                x += 2;
            }
            if x < x1 {
                core::ptr::write_volatile(row.add(x), col);
            }
        }
    }

    unsafe fn fill_vgrad(&self, y0: usize, y1: usize, top: u32, bot: u32) {
        let y1 = y1.min(self.h);
        let span = y1.saturating_sub(y0).max(1);
        let (r0, g0, b0) = ((top >> 16) & 0xFF, (top >> 8) & 0xFF, top & 0xFF);
        let (r1, g1, b1) = ((bot >> 16) & 0xFF, (bot >> 8) & 0xFF, bot & 0xFF);
        for y in y0..y1 {
            let t = y - y0;
            let r = (r0 as i32 + ((r1 as i32 - r0 as i32) * t as i32) / span as i32) as u32;
            let g = (g0 as i32 + ((g1 as i32 - g0 as i32) * t as i32) / span as i32) as u32;
            let b = (b0 as i32 + ((b1 as i32 - b0 as i32) * t as i32) / span as i32) as u32;
            let col = (r << 16) | (g << 8) | b;
            self.fill_rect(0, y, self.w, 1, col);
        }
    }

    /// Rounded rectangle (4px corner chamfer for crisp modern look without slow sqrt).
    unsafe fn draw_round_card(
        &self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        bg: u32,
        border: u32,
        border_w: usize,
    ) {
        if w < 12 || h < 12 {
            return;
        }
        // Fill interior with chamfered 4px corners
        self.fill_rect(x + 4, y, w - 8, h, bg);
        self.fill_rect(x + 2, y + 1, w - 4, h - 2, bg);
        self.fill_rect(x + 1, y + 2, w - 2, h - 4, bg);
        self.fill_rect(x, y + 4, w, h - 8, bg);

        // Top & bottom borders
        self.fill_rect(x + 4, y, w - 8, border_w, border);
        self.fill_rect(x + 4, y + h - border_w, w - 8, border_w, border);
        // Left & right borders
        self.fill_rect(x, y + 4, border_w, h - 8, border);
        self.fill_rect(x + w - border_w, y + 4, border_w, h - 8, border);
        // Corner pixels
        for &(cx, cy) in &[
            (x + 2, y + 1), (x + 3, y + 1), (x + 1, y + 2), (x + 1, y + 3),
            (x + w - 3, y + 1), (x + w - 4, y + 1), (x + w - 2, y + 2), (x + w - 2, y + 3),
            (x + 2, y + h - 2), (x + 3, y + h - 2), (x + 1, y + h - 3), (x + 1, y + h - 4),
            (x + w - 3, y + h - 2), (x + w - 4, y + h - 2), (x + w - 2, y + h - 3), (x + w - 2, y + h - 4),
        ] {
            self.fill_rect(cx, cy, border_w, border_w, border);
        }
    }

    /// Draw a clean geometric diamond/crystal Silica emblem.
    unsafe fn draw_logo(&self, cx: usize, cy: usize, r: usize) {
        for dy in -(r as isize)..=(r as isize) {
            let span = (r as isize - dy.abs()) as usize;
            let y = (cy as isize + dy) as usize;
            let x0 = cx.saturating_sub(span);
            let col = if dy < 0 { COL_ACCENT } else { COL_ACCENT_DIM };
            self.fill_rect(x0, y, span * 2 + 1, 1, col);
        }
        // Inner bright core diamond
        let ir = r / 2;
        for dy in -(ir as isize)..=(ir as isize) {
            let span = (ir as isize - dy.abs()) as usize;
            let y = (cy as isize + dy) as usize;
            let x0 = cx.saturating_sub(span);
            self.fill_rect(x0, y, span * 2 + 1, 1, COL_TEXT);
        }
    }

    unsafe fn draw_text(&self, x: usize, y: usize, s: &str, col: u32, scale: usize) {
        let step = 8 * scale;
        for (i, b) in s.bytes().enumerate() {
            let idx = if (0x20..=0x7E).contains(&b) {
                (b - 0x20) as usize
            } else {
                0
            };
            let glyph = FONT8X8[idx];
            let gx0 = x + i * step;
            if gx0 + step > self.w {
                break;
            }
            for (gy, bits) in glyph.iter().enumerate() {
                if *bits == 0 {
                    continue;
                }
                let py = y + gy * scale;
                for gx in 0..8usize {
                    if (bits & (0x80 >> gx)) != 0 {
                        if scale == 1 {
                            self.put_px(gx0 + gx, py, col);
                        } else {
                            self.fill_rect(gx0 + gx * scale, py, scale, scale, col);
                        }
                    }
                }
            }
        }
    }

    unsafe fn draw_pill(&self, x: usize, y: usize, text: &str, bg: u32, fg: u32, scale: usize) {
        let tw = text.len() * 8 * scale;
        let pw = tw + 24;
        let ph = 8 * scale + 14;
        self.draw_round_card(x, y, pw, ph, bg, bg, 1);
        self.draw_text(x + 12, y + 7, text, fg, scale);
    }
}

fn fmt_u32<'a>(mut v: u32, buf: &'a mut [u8; 16]) -> &'a str {
    if v == 0 {
        return "0";
    }
    let mut tmp = [0u8; 16];
    let mut len = 0usize;
    while v > 0 && len < 16 {
        tmp[len] = b'0' + (v % 10) as u8;
        v /= 10;
        len += 1;
    }
    for i in 0..len {
        buf[i] = tmp[len - 1 - i];
    }
    core::str::from_utf8(&buf[..len]).unwrap_or("0")
}

unsafe fn print_ascii_serial(out: *mut SimpleTextOutputProtocol, s: &str) {
    if out.is_null() {
        return;
    }
    let mut buf = [0u16; 128];
    let mut i = 0usize;
    for b in s.bytes() {
        if b == b'\n' {
            if i + 2 >= buf.len() {
                buf[i] = 0;
                let _ = ((*out).output_string)(out, buf.as_ptr());
                i = 0;
            }
            buf[i] = b'\r' as u16;
            buf[i + 1] = b'\n' as u16;
            i += 2;
        } else {
            if i + 1 >= buf.len() {
                buf[i] = 0;
                let _ = ((*out).output_string)(out, buf.as_ptr());
                i = 0;
            }
            buf[i] = b as u16;
            i += 1;
        }
    }
    if i > 0 {
        buf[i] = 0;
        let _ = ((*out).output_string)(out, buf.as_ptr());
    }
}

unsafe fn draw_chrome(c: &GopCanvas, subtitle: &str, footer: &str) {
    // Smooth dark gradient background
    c.fill_vgrad(0, c.h, COL_BG_TOP, COL_BG_BOT);

    // Top bar
    let bar_h = 84;
    c.fill_rect(0, 0, c.w, bar_h, COL_HEADER);
    c.fill_rect(0, bar_h, c.w, 2, COL_DIVIDER);

    // Crystal logo + SILICA title
    c.draw_logo(48, bar_h / 2, 18);
    c.draw_text(82, 20, "SILICA", COL_TEXT, 3);
    c.draw_text(84, 50, subtitle, COL_MUTED, 1);

    // Right-side hardware pill
    let mut res_buf = [0u8; 32];
    let mut w_b = [0u8; 16];
    let mut h_b = [0u8; 16];
    let ws = fmt_u32(c.w as u32, &mut w_b);
    let hs = fmt_u32(c.h as u32, &mut h_b);
    let mut p = 0usize;
    for part in ["x86_64 -> ARM64  |  ", ws, "x", hs] {
        let pb = part.as_bytes();
        let n = pb.len().min(res_buf.len() - p);
        res_buf[p..p + n].copy_from_slice(&pb[..n]);
        p += n;
    }
    let res_str = core::str::from_utf8(&res_buf[..p]).unwrap_or("x86_64 -> ARM64");
    let pill_w = res_str.len() * 8 + 24;
    if c.w > pill_w + 32 {
        c.draw_pill(c.w - pill_w - 32, 26, res_str, COL_BADGE_BG, COL_ACCENT, 1);
    }

    // Bottom footer bar
    let foot_h = 46;
    c.fill_rect(0, c.h - foot_h, c.w, foot_h, COL_HEADER);
    c.fill_rect(0, c.h - foot_h, c.w, 1, COL_DIVIDER);
    c.draw_text(36, c.h - foot_h + 15, footer, COL_MUTED, 2);
}

unsafe fn draw_countdown_bar(c: &GopCanvas, ticks: Option<u32>, max_ticks: u32, settings: &BootSettings) {
    let card_w = (c.w.saturating_sub(120)).min(840);
    let cx = (c.w - card_w) / 2;
    let y = c.h.saturating_sub(112);

    // Clear strip
    c.fill_rect(cx, y - 4, card_w, 54, COL_BG_BOT);

    if let Some(t) = ticks {
        let mut s_buf = [0u8; 16];
        let secs = (t + 19) / 20;
        let ss = fmt_u32(secs, &mut s_buf);
        let target = settings.default_os.label();
        c.draw_text(cx, y, "Auto-booting ", COL_MUTED, 2);
        c.draw_text(cx + 13 * 16, y, target, COL_ACCENT, 2);
        c.draw_text(cx + (13 + target.len()) * 16, y, " in ", COL_MUTED, 2);
        c.draw_text(cx + (17 + target.len()) * 16, y, ss, COL_BADGE_WARN, 2);
        c.draw_text(cx + (17 + target.len() + ss.len()) * 16, y, "s", COL_BADGE_WARN, 2);

        // Progress bar track + smooth fill
        let bar_y = y + 26;
        c.fill_rect(cx, bar_y, card_w, 8, COL_TRACK);
        let fill_w = (card_w * (t as usize)) / (max_ticks as usize).max(1);
        c.fill_rect(cx, bar_y, fill_w, 8, COL_ACCENT);
    } else {
        c.draw_text(cx, y + 6, "Auto-boot paused  -  Use Arrow Keys & Enter", COL_MUTED, 2);
    }
}

unsafe fn draw_main_page(c: &GopCanvas, selected: usize, ticks: Option<u32>, max_ticks: u32, settings: &BootSettings) {
    draw_chrome(
        c,
        "UEFI Firmware v0.3  |  Bare-Metal Ring 0 Multi-ISA Platform",
        "Up/Down: Navigate   Enter: Open   R: Reboot",
    );

    let card_w = (c.w.saturating_sub(120)).min(840);
    let cx = (c.w - card_w) / 2;
    let start_y = 136;

    c.draw_text(cx, start_y - 30, "FIRMWARE MENU", COL_ACCENT, 2);

    let items: [(&str, &str, &str); 3] = [
        ("Boot Manager", "Launch ARM64 Linux, macOS 15.5, Windows on ARM, or GPU Fast-Test", "ENTER"),
        ("Silica Setup Utility", "Configure Default OS, Timer, RAM, SMP Cores, HUD, Xe2 GPU & Linux", "SETUP"),
        ("Reboot System", "Perform immediate x86_64 hardware reset", "RESET"),
    ];

    let card_h = 92;
    let gap = 18;
    for (idx, (title, desc, tag)) in items.iter().enumerate() {
        let y = start_y + idx * (card_h + gap);
        let is_sel = idx == selected;
        let bg = if is_sel { COL_CARD_SEL } else { COL_CARD };
        let border = if is_sel { COL_ACCENT } else { COL_CARD_BORDER };
        c.draw_round_card(cx, y, card_w, card_h, bg, border, if is_sel { 2 } else { 1 });
        if is_sel {
            c.fill_rect(cx + 2, y + 10, 6, card_h - 20, COL_ACCENT);
        }
        c.draw_text(cx + 28, y + 18, title, COL_TEXT, 2);
        c.draw_text(cx + 28, y + 52, desc, COL_MUTED, 1);

        let pill_bg = if is_sel { COL_ACCENT_DIM } else { COL_BADGE_BG };
        let pill_fg = if is_sel { COL_TEXT } else { COL_MUTED };
        let pw = tag.len() * 8 + 24;
        c.draw_pill(cx + card_w - pw - 24, y + 30, tag, pill_bg, pill_fg, 1);
    }

    draw_countdown_bar(c, ticks, max_ticks, settings);
}

unsafe fn draw_boot_manager_page(c: &GopCanvas, selected: usize, settings: &BootSettings) {
    draw_chrome(
        c,
        "Boot Manager  |  Select Guest Operating System or Hardware Diagnostic",
        "Up/Down: Select   Enter: Boot   ESC: Back to Main Menu",
    );

    let card_w = (c.w.saturating_sub(120)).min(840);
    let cx = (c.w - card_w) / 2;
    let start_y = 132;

    c.draw_text(cx, start_y - 30, "BOOTABLE ENTRIES", COL_ACCENT, 2);

    let items: [(&str, &str, &str, u32); 5] = [
        (
            "ARM64 Linux (Alpine 6.12)",
            "aarch64 Kernel + simpledrm GOP + VirtIO Kbd/Mouse/Net + fastfetch + bash",
            "AARCH64",
            COL_BADGE_ON,
        ),
        (
            "macOS 15.5 (VirtualMac2,1)",
            "ARM64e XNU Kernel + AppleParavirtGPU + Intel Arc 130V Xe2 Acceleration",
            "ARM64E",
            COL_ACCENT,
        ),
        (
            "Windows on ARM (WoA / WinPE)",
            "ARM64 UEFI bootaa64.efi + ACPI 6.3 + GOP + Ring 0 DBT (Experimental)",
            "WOA64",
            COL_ACCENT,
        ),
        (
            "Arc 130V GPU & Input Fast-Test",
            "3-Second Bare-Metal Xe2 Execlist BCS0/RCS0 & TrackPoint Hardware Check",
            "DIAG",
            COL_BADGE_WARN,
        ),
        (
            "Back to Main Menu",
            "Return to Silica UEFI Firmware top screen",
            "ESC",
            COL_MUTED,
        ),
    ];

    let card_h = 70;
    let gap = 10;
    for (idx, (title, desc, tag, tag_col)) in items.iter().enumerate() {
        let y = start_y + idx * (card_h + gap);
        let is_sel = idx == selected;
        let bg = if is_sel { COL_CARD_SEL } else { COL_CARD };
        let border = if is_sel { COL_ACCENT } else { COL_CARD_BORDER };
        c.draw_round_card(cx, y, card_w, card_h, bg, border, if is_sel { 2 } else { 1 });
        if is_sel {
            c.fill_rect(cx + 2, y + 8, 6, card_h - 16, COL_ACCENT);
        }
        c.draw_text(cx + 28, y + 12, title, COL_TEXT, 2);
        c.draw_text(cx + 28, y + 42, desc, COL_MUTED, 1);

        let pw = tag.len() * 8 + 24;
        c.draw_pill(cx + card_w - pw - 24, y + 20, tag, COL_BADGE_BG, *tag_col, 1);
    }

    // Active Linux summary strip
    let sy = start_y + 5 * (card_h + gap) + 10;
    if sy + 20 < c.h - 50 {
        let mut mb = [0u8; 16];
        let mbs = fmt_u32(settings.linux_ram_mb as u32, &mut mb);
        c.draw_text(cx, sy, "Linux Config: RAM=", COL_MUTED, 1);
        c.draw_text(cx + 18 * 8, sy, mbs, COL_TEXT, 1);
        c.draw_text(cx + (18 + mbs.len()) * 8, sy, " MiB  |  KPTI=", COL_MUTED, 1);
        let kpti = if settings.linux_kpti_off { "OFF (Fast)" } else { "ON" };
        c.draw_text(cx + (32 + mbs.len()) * 8, sy, kpti, COL_BADGE_ON, 1);
    }
}

unsafe fn draw_text_edit_card(c: &GopCanvas, settings: &BootSettings, field: usize, editing: bool) {
    let total_w = (c.w.saturating_sub(80)).min(960);
    let cx = (c.w - total_w) / 2;
    let col_gap = 18;
    let col_w = (total_w - col_gap) / 2;
    let start_y = 114;
    let row_h = 42;
    let gap = 7;
    let x = cx + (field / 8) * (col_w + col_gap);
    let y = start_y + (field % 8) * (row_h + gap);

    let (label, raw_bytes, raw_len, fallback) = if field == 4 {
        ("Host Name", &settings.host_name, settings.host_name_len as usize, settings.host_name_str())
    } else {
        ("CPU Name", &settings.cpu_name, settings.cpu_name_len as usize, settings.cpu_name_str())
    };

    let mut id_buf = [0u8; 32];
    let val: &str = if editing {
        let n = raw_len.min(24);
        id_buf[..n].copy_from_slice(&raw_bytes[..n]);
        id_buf[n] = b'_';
        core::str::from_utf8(&id_buf[..n + 1]).unwrap_or("_")
    } else {
        fallback
    };

    c.draw_round_card(x, y, col_w, row_h, COL_CARD_SEL, COL_ACCENT, 2);
    c.fill_rect(x + 2, y + 6, 5, row_h - 12, COL_ACCENT);
    c.draw_text(x + 18, y + 13, label, COL_TEXT, 2);

    let vcol = if editing { COL_ACCENT } else { COL_BADGE_ON };
    let pbg = if editing { COL_HEADER } else { COL_BADGE_BG };
    let pw = val.len() * 8 + 24;
    if pw + 16 < col_w {
        c.draw_pill(x + col_w - pw - 14, y + 10, val, pbg, vcol, 1);
    }
}

unsafe fn draw_setup_page(
    c: &GopCanvas,
    selected: usize,
    settings: &BootSettings,
    status_note: &str,
    dirty: bool,
    editing_field: Option<usize>,
) {
    draw_chrome(
        c,
        "Silica Setup Utility  |  Firmware & Guest Hardware Parameters",
        "Arrows: Move   Enter/Space: Change   F10: Save & Exit   ESC: Discard",
    );

    let total_w = (c.w.saturating_sub(80)).min(960);
    let cx = (c.w - total_w) / 2;
    let col_gap = 18;
    let col_w = (total_w - col_gap) / 2;
    let start_y = 114;

    c.draw_text(cx, start_y - 26, "SYSTEM CONFIGURATION", COL_ACCENT, 2);
    let badge_text = if dirty { "Unsaved (F10 Save / ESC Discard)" } else { status_note };
    let badge_col = if dirty { COL_BADGE_WARN } else { COL_BADGE_ON };
    let bw = badge_text.len() * 8 + 24;
    if bw < total_w {
        c.draw_pill(cx + total_w - bw, start_y - 30, badge_text, COL_BADGE_BG, badge_col, 1);
    }

    let timeout_str = match settings.boot_timeout_sec {
        0 => "Off",
        5 => "5 sec",
        10 => "10 sec",
        _ => "3 sec",
    };
    let ram_str = match settings.linux_ram_mb {
        512 => "512 MiB",
        2048 => "2048 MiB",
        3072 => "3072 MiB",
        4096 => "4096 MiB",
        _ => "1024 MiB",
    };
    let smp_str = match settings.smp_cores {
        1 => "1 Core",
        2 => "2 Cores",
        4 => "4 Cores",
        _ => "Auto (All)",
    };
    let mut host_id_buf = [0u8; 32];
    let host_id_str: &str = if editing_field == Some(4) {
        let n = (settings.host_name_len as usize).min(24);
        host_id_buf[..n].copy_from_slice(&settings.host_name[..n]);
        host_id_buf[n] = b'_';
        core::str::from_utf8(&host_id_buf[..n + 1]).unwrap_or("_")
    } else {
        settings.host_name_str()
    };
    let mut cpu_id_buf = [0u8; 32];
    let cpu_id_str: &str = if editing_field == Some(5) {
        let n = (settings.cpu_name_len as usize).min(24);
        cpu_id_buf[..n].copy_from_slice(&settings.cpu_name[..n]);
        cpu_id_buf[n] = b'_';
        core::str::from_utf8(&cpu_id_buf[..n + 1]).unwrap_or("_")
    } else {
        settings.cpu_name_str()
    };
    let log_str = match settings.linux_loglevel {
        1 => "Quiet",
        2 => "Debug",
        _ => "Normal",
    };

    // 15 items arranged in 2 columns x 8 rows (0..8 left, 8..15 right)
    let items: [(&str, &str, bool, &str); 15] = [
        (
            "Boot OS",
            settings.default_os.label(),
            true,
            "Default OS launched automatically when the boot delay expires.",
        ),
        (
            "Boot Delay",
            timeout_str,
            settings.boot_timeout_sec > 0,
            "Auto-boot countdown timer (Off stays in Firmware Menu indefinitely).",
        ),
        (
            "Memory",
            ram_str,
            true,
            "Contiguous physical RAM allocated for ARM64 Linux / Windows on ARM.",
        ),
        (
            "CPU Cores",
            smp_str,
            settings.smp_cores == 0 || settings.smp_cores >= 2,
            "Maximum host CPU cores exposed via ACPI MADT / DT to guest OS.",
        ),
        (
            "Host Name",
            host_id_str,
            true,
            if editing_field == Some(4) {
                "Type Host name (max 24 chars)  |  Bksp: Delete  |  Enter: Done  |  ESC: Cancel"
            } else {
                "DTB /model (fastfetch Host:)  |  Enter: Edit  |  Space: Preset  |  Bksp: Clear"
            },
        ),
        (
            "CPU Name",
            cpu_id_str,
            true,
            if editing_field == Some(5) {
                "Type CPU name (max 24 chars)  |  Bksp: Delete  |  Enter: Done  |  ESC: Cancel"
            } else {
                "fastfetch CPU: & MIDR_EL1  |  Enter: Edit  |  Space: Preset  |  Bksp: Clear"
            },
        ),
        (
            "Overlay HUD",
            if settings.show_hud { "Visible" } else { "Hidden" },
            settings.show_hud,
            "Show or hide the top [Silica] telemetry bar during guest execution.",
        ),
        (
            "Xe2 GPU Accel",
            if settings.xe2_hw { "Auto HW" } else { "SW Only" },
            settings.xe2_hw,
            "Enable bare-metal Intel Arc 130V Xe2 GuC/BCS/RCS acceleration for macOS.",
        ),
        (
            "Linux Output",
            if settings.linux_fb_console { "GOP+Ser" } else { "Serial" },
            settings.linux_fb_console,
            "Route Linux kernel & tty0 shell to GOP framebuffer + COM1 or COM1 only.",
        ),
        (
            "Linux KPTI",
            if settings.linux_kpti_off { "OFF (Fast)" } else { "ON" },
            settings.linux_kpti_off,
            "Disable ARM64 KPTI page-table isolation for faster system calls.",
        ),
        (
            "Linux Shell",
            if settings.linux_direct_sh { "/bin/sh" } else { "/init" },
            !settings.linux_direct_sh,
            "Boot full Alpine /init (VirtIO + bash) or drop straight to /bin/sh.",
        ),
        (
            "Linux Logs",
            log_str,
            settings.linux_loglevel != 2,
            "Control Linux kernel boot verbosity (Normal, Quiet, or Debug).",
        ),
        (
            "Load Defaults",
            "RESET",
            false,
            "Restore all Silica UEFI Setup options back to factory defaults.",
        ),
        (
            "Discard & Exit",
            "ESC",
            false,
            "Discard unsaved changes and return to the Firmware Menu without saving.",
        ),
        (
            "Save & Exit",
            "F10",
            true,
            "Save settings to ESP \\EFI\\Silica\\setup.cfg + UEFI NVRAM and return.",
        ),
    ];

    let row_h = 42;
    let gap = 7;
    for (idx, (label, val, highlight, _)) in items.iter().enumerate() {
        let col = idx / 8;
        let row = idx % 8;
        let x = cx + col * (col_w + col_gap);
        let y = start_y + row * (row_h + gap);
        let is_sel = idx == selected;
        let bg = if is_sel { COL_CARD_SEL } else { COL_CARD };
        let border = if is_sel { COL_ACCENT } else { COL_CARD_BORDER };
        c.draw_round_card(x, y, col_w, row_h, bg, border, if is_sel { 2 } else { 1 });
        if is_sel {
            c.fill_rect(x + 2, y + 6, 5, row_h - 12, COL_ACCENT);
        }
        c.draw_text(x + 18, y + 13, label, COL_TEXT, 2);

        let is_editing = editing_field == Some(idx);
        let vcol = if is_editing {
            COL_ACCENT
        } else if *highlight {
            COL_BADGE_ON
        } else {
            COL_BADGE_WARN
        };
        let pw = val.len() * 8 + 24;
        if pw + 16 < col_w {
            let pbg = if is_editing { COL_HEADER } else { COL_BADGE_BG };
            c.draw_pill(x + col_w - pw - 14, y + 10, val, pbg, vcol, 1);
        }
    }

    // Bottom help strip describing the selected option
    let help_y = start_y + 8 * (row_h + gap) + 6;
    if help_y + 32 < c.h - 46 {
        c.draw_round_card(cx, help_y, total_w, 32, COL_CARD, COL_CARD_BORDER, 1);
        let desc = items[selected.min(items.len() - 1)].3;
        c.draw_text(cx + 16, help_y + 12, desc, COL_MUTED, 1);
    }
}

/// Run the modern GOP pixel-drawn UEFI Boot Manager & Setup Utility.
pub unsafe fn run_boot_menu(
    con_in: *mut SimpleTextInputProtocol,
    con_out: *mut SimpleTextOutputProtocol,
    stall: extern "efiapi" fn(usize) -> EfiStatus,
    gop_base: u64,
    gop_w: u32,
    gop_h: u32,
    gop_row_bytes: u32,
    initial_settings: BootSettings,
    loaded_from: &'static str,
    mut on_save: impl FnMut(&BootSettings) -> SaveStatus,
) -> (BootAction, BootSettings) {
    let mut settings = initial_settings;
    let mut setup_snapshot = settings;
    let mut setup_status: &'static str = loaded_from;
    let mut setup_dirty = false;
    let mut editing_field: Option<usize> = None;
    let mut edit_backup: ([u8; 32], u8) = ([0; 32], 0);
    if con_in.is_null() {
        return (BootAction::MacOs, settings);
    }

    print_ascii_serial(con_out, "[Silica] UEFI Boot Menu ready\n");

    let canvas = GopCanvas::new(gop_base, gop_w, gop_h, gop_row_bytes);
    if !con_out.is_null() {
        let _ = ((*con_out).enable_cursor)(con_out, false);
    }

    let mut page = MenuPage::Main;
    let mut main_sel: usize = 0;
    let mut boot_sel: usize = settings.default_os.boot_sel();
    let mut setup_sel: usize = 0;
    let mut max_ticks: u32 = (settings.boot_timeout_sec as u32) * 20;
    let mut countdown_ticks: Option<u32> = if max_ticks > 0 { Some(max_ticks) } else { None };

    if let Some(ref c) = canvas {
        draw_main_page(c, main_sel, countdown_ticks, max_ticks, &settings);
    }

    let clear_to_dark = |canvas: &Option<GopCanvas>| {
        if let Some(c) = canvas {
            c.fill_rect(0, 0, c.w, c.h, 0x0000_0000);
        }
    };

    loop {
        let mut key = EfiInputKey {
            scan_code: 0,
            unicode_char: 0,
        };
        if ((*con_in).read_key_stroke)(con_in, &mut key) == EFI_SUCCESS {
            let was_counting = countdown_ticks.is_some();
            countdown_ticks = None;
            let sc = key.scan_code;
            let ch = key.unicode_char;

            match page {
                MenuPage::Main => {
                    if sc == 0x01 {
                        main_sel = if main_sel == 0 { 2 } else { main_sel - 1 };
                        if let Some(ref c) = canvas {
                            draw_main_page(c, main_sel, None, max_ticks, &settings);
                        }
                    } else if sc == 0x02 {
                        main_sel = (main_sel + 1) % 3;
                        if let Some(ref c) = canvas {
                            draw_main_page(c, main_sel, None, max_ticks, &settings);
                        }
                    } else if ch == b'\r' as u16 || ch == b'\n' as u16 {
                        match main_sel {
                            0 => {
                                page = MenuPage::BootManager;
                                boot_sel = settings.default_os.boot_sel();
                                if let Some(ref c) = canvas {
                                    draw_boot_manager_page(c, boot_sel, &settings);
                                }
                            }
                            1 => {
                                page = MenuPage::Setup;
                                setup_sel = 0;
                                setup_snapshot = settings;
                                setup_dirty = false;
                                editing_field = None;
                                if let Some(ref c) = canvas {
                                    draw_setup_page(c, setup_sel, &settings, setup_status, setup_dirty, editing_field);
                                }
                            }
                            _ => return (BootAction::Reboot, settings),
                        }
                    } else if was_counting {
                        if let Some(ref c) = canvas {
                            draw_countdown_bar(c, None, max_ticks, &settings);
                        }
                    }
                }
                MenuPage::BootManager => {
                    if sc == 0x17 {
                        page = MenuPage::Main;
                        if let Some(ref c) = canvas {
                            draw_main_page(c, main_sel, None, max_ticks, &settings);
                        }
                    } else if sc == 0x01 {
                        boot_sel = if boot_sel == 0 { 4 } else { boot_sel - 1 };
                        if let Some(ref c) = canvas {
                            draw_boot_manager_page(c, boot_sel, &settings);
                        }
                    } else if sc == 0x02 {
                        boot_sel = (boot_sel + 1) % 5;
                        if let Some(ref c) = canvas {
                            draw_boot_manager_page(c, boot_sel, &settings);
                        }
                    } else if ch == b'\r' as u16 || ch == b'\n' as u16 {
                        match boot_sel {
                            0 => {
                                clear_to_dark(&canvas);
                                return (BootAction::Linux, settings);
                            }
                            1 => {
                                clear_to_dark(&canvas);
                                return (BootAction::MacOs, settings);
                            }
                            2 => {
                                clear_to_dark(&canvas);
                                return (BootAction::WindowsArm64, settings);
                            }
                            3 => {
                                clear_to_dark(&canvas);
                                return (BootAction::GpuFastTest, settings);
                            }
                            _ => {
                                page = MenuPage::Main;
                                if let Some(ref c) = canvas {
                                    draw_main_page(c, main_sel, None, max_ticks, &settings);
                                }
                            }
                        }
                    }
                }
                MenuPage::Setup => {
                    // Inline text editor for custom Host Name (4) or CPU Name (5)
                    if let Some(field) = editing_field {
                        let mut text_changed = false;
                        let mut exit_edit = false;
                        let (buf, len_ref) = if field == 4 {
                            (&mut settings.host_name, &mut settings.host_name_len)
                        } else {
                            (&mut settings.cpu_name, &mut settings.cpu_name_len)
                        };
                        if sc == 0x17 {
                            // ESC: cancel edit
                            *buf = edit_backup.0;
                            *len_ref = edit_backup.1;
                            editing_field = None;
                            exit_edit = true;
                        } else if ch == b'\r' as u16 || ch == b'\n' as u16 {
                            // Enter: commit edit
                            editing_field = None;
                            if *buf != edit_backup.0 || *len_ref != edit_backup.1 {
                                setup_dirty = true;
                            }
                            exit_edit = true;
                        } else if ch == 0x08 || sc == 0x08 {
                            // Backspace (do not redraw when already empty)
                            if *len_ref > 0 {
                                *len_ref -= 1;
                                buf[*len_ref as usize] = 0;
                                text_changed = true;
                            }
                        } else if (0x20..=0x7E).contains(&ch) && *len_ref < 24 {
                            let idx = *len_ref as usize;
                            buf[idx] = ch as u8;
                            *len_ref += 1;
                            text_changed = true;
                        }
                        if exit_edit {
                            if let Some(ref c) = canvas {
                                draw_setup_page(c, setup_sel, &settings, setup_status, setup_dirty, editing_field);
                            }
                        } else if text_changed {
                            if let Some(ref c) = canvas {
                                draw_text_edit_card(c, &settings, field, true);
                            }
                        }
                        let _ = stall(10_000);
                        continue;
                    }
                    // ESC (0x17): Discard changes & return without saving
                    if sc == 0x17 {
                        settings = setup_snapshot;
                        setup_dirty = false;
                        max_ticks = (settings.boot_timeout_sec as u32) * 20;
                        page = MenuPage::Main;
                        if let Some(ref c) = canvas {
                            draw_main_page(c, main_sel, None, max_ticks, &settings);
                        }
                    // F10 (0x14): Save & Return to Main Menu
                    } else if sc == 0x14 {
                        if setup_dirty {
                            let st = on_save(&settings);
                            setup_status = st.label();
                            setup_dirty = false;
                        }
                        max_ticks = (settings.boot_timeout_sec as u32) * 20;
                        page = MenuPage::Main;
                        if let Some(ref c) = canvas {
                            draw_main_page(c, main_sel, None, max_ticks, &settings);
                        }
                    } else if sc == 0x01 {
                        setup_sel = (setup_sel + 14) % 15;
                        if let Some(ref c) = canvas {
                            draw_setup_page(c, setup_sel, &settings, setup_status, setup_dirty, editing_field);
                        }
                    } else if sc == 0x02 {
                        setup_sel = (setup_sel + 1) % 15;
                        if let Some(ref c) = canvas {
                            draw_setup_page(c, setup_sel, &settings, setup_status, setup_dirty, editing_field);
                        }
                    } else if sc == 0x03 || sc == 0x04 {
                        let next = if setup_sel < 8 {
                            (setup_sel + 8).min(14)
                        } else {
                            setup_sel - 8
                        };
                        setup_sel = next;
                        if let Some(ref c) = canvas {
                            draw_setup_page(c, setup_sel, &settings, setup_status, setup_dirty, editing_field);
                        }
                    } else if (ch == 0x08 || sc == 0x08) && (setup_sel == 4 || setup_sel == 5) {
                        if setup_sel == 4 && settings.host_name_len > 0 {
                            settings.host_name = [0; 32];
                            settings.host_name_len = 0;
                            setup_dirty = true;
                        } else if setup_sel == 5 && settings.cpu_name_len > 0 {
                            settings.cpu_name = [0; 32];
                            settings.cpu_name_len = 0;
                            setup_dirty = true;
                        }
                        if let Some(ref c) = canvas {
                            draw_setup_page(c, setup_sel, &settings, setup_status, setup_dirty, editing_field);
                        }
                    } else if ch == b' ' as u16 || ch == b'\r' as u16 || ch == b'\n' as u16 {
                        match setup_sel {
                            0 => {
                                settings.default_os = settings.default_os.next();
                                setup_dirty = true;
                            }
                            1 => {
                                settings.boot_timeout_sec = match settings.boot_timeout_sec {
                                    0 => 3,
                                    3 => 5,
                                    5 => 10,
                                    _ => 0,
                                };
                                setup_dirty = true;
                            }
                            2 => {
                                settings.linux_ram_mb = match settings.linux_ram_mb {
                                    512 => 1024,
                                    1024 => 2048,
                                    2048 => 3072,
                                    3072 => 4096,
                                    _ => 512,
                                };
                                setup_dirty = true;
                            }
                            3 => {
                                settings.smp_cores = match settings.smp_cores {
                                    0 => 1,
                                    1 => 2,
                                    2 => 4,
                                    _ => 0,
                                };
                                setup_dirty = true;
                            }
                            4 => {
                                if ch == b' ' as u16 {
                                    settings.cpu_profile = (settings.cpu_profile + 1) % 5;
                                    settings.host_name = [0; 32];
                                    settings.host_name_len = 0;
                                    setup_dirty = true;
                                } else {
                                    edit_backup = (settings.host_name, settings.host_name_len);
                                    if settings.host_name_len == 0 {
                                        let preset = settings.cpu_preset_label();
                                        settings.set_host_name(preset);
                                    }
                                    editing_field = Some(4);
                                }
                            }
                            5 => {
                                if ch == b' ' as u16 {
                                    settings.cpu_profile = (settings.cpu_profile + 1) % 5;
                                    settings.cpu_name = [0; 32];
                                    settings.cpu_name_len = 0;
                                    setup_dirty = true;
                                } else {
                                    edit_backup = (settings.cpu_name, settings.cpu_name_len);
                                    if settings.cpu_name_len == 0 {
                                        let preset = settings.cpu_preset_label();
                                        settings.set_cpu_name(preset);
                                    }
                                    editing_field = Some(5);
                                }
                            }
                            6 => {
                                settings.show_hud = !settings.show_hud;
                                setup_dirty = true;
                            }
                            7 => {
                                settings.xe2_hw = !settings.xe2_hw;
                                setup_dirty = true;
                            }
                            8 => {
                                settings.linux_fb_console = !settings.linux_fb_console;
                                setup_dirty = true;
                            }
                            9 => {
                                settings.linux_kpti_off = !settings.linux_kpti_off;
                                setup_dirty = true;
                            }
                            10 => {
                                settings.linux_direct_sh = !settings.linux_direct_sh;
                                setup_dirty = true;
                            }
                            11 => {
                                settings.linux_loglevel = (settings.linux_loglevel + 1) % 3;
                                setup_dirty = true;
                            }
                            12 => {
                                settings = BootSettings::default_settings();
                                setup_dirty = true;
                            }
                            13 => {
                                // Discard & Exit (no save)
                                settings = setup_snapshot;
                                setup_dirty = false;
                                max_ticks = (settings.boot_timeout_sec as u32) * 20;
                                page = MenuPage::Main;
                                if let Some(ref c) = canvas {
                                    draw_main_page(c, main_sel, None, max_ticks, &settings);
                                }
                                continue;
                            }
                            _ => {
                                // Save & Exit
                                if setup_dirty {
                                    let st = on_save(&settings);
                                    setup_status = st.label();
                                    setup_dirty = false;
                                }
                                max_ticks = (settings.boot_timeout_sec as u32) * 20;
                                page = MenuPage::Main;
                                if let Some(ref c) = canvas {
                                    draw_main_page(c, main_sel, None, max_ticks, &settings);
                                }
                                continue;
                            }
                        }
                        if let Some(ref c) = canvas {
                            draw_setup_page(c, setup_sel, &settings, setup_status, setup_dirty, editing_field);
                        }
                    }
                }
            }
        } else if let Some(ticks) = countdown_ticks {
            if ticks == 0 {
                clear_to_dark(&canvas);
                return (settings.default_os.boot_action(), settings);
            }
            let next_ticks = ticks - 1;
            countdown_ticks = Some(next_ticks);
            if let Some(ref c) = canvas {
                draw_countdown_bar(c, Some(next_ticks), max_ticks, &settings);
            }
        }
        let _ = stall(50_000); // 50ms -> smooth 20 FPS progress bar
    }
}
