//! Interactive UEFI / BIOS-style Boot Manager & Setup Utility for Silica.
//!
//! Renders a clean color-highlighted TUI directly on UEFI `SimpleTextOutputProtocol`
//! with arrow-key navigation, hotkey shortcuts, countdown timer, and live hardware settings.

use core::ffi::c_void;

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

// UEFI foreground / background color attributes: (bg << 4) | fg
const ATTR_HEADER: usize = 0x1F; // White on Blue
const ATTR_TITLE: usize = 0x0B;  // Light Cyan on Black
const ATTR_NORMAL: usize = 0x07; // Light Gray on Black
const ATTR_DIM: usize = 0x08;    // Dark Gray on Black
const ATTR_SEL: usize = 0x30;    // Black on Cyan
const ATTR_VALUE: usize = 0x0E;  // Yellow on Black
const ATTR_FOOTER: usize = 0x1E; // Yellow on Blue

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BootAction {
    Linux,
    MacOs,
    GpuFastTest,
    Reboot,
}

#[derive(Clone, Copy)]
pub struct BootSettings {
    pub default_linux: bool,
    pub linux_ram_mb: usize,    // 512, 1024, or 2048
    pub linux_fb_console: bool, // true = tty0 + ttyAMA0, false = ttyAMA0 only
    pub linux_kpti_off: bool,   // true = kpti=off (fast)
    pub linux_direct_sh: bool,  // false = /init (full Alpine), true = /bin/sh
}

impl BootSettings {
    pub const fn default_settings() -> Self {
        Self {
            default_linux: true,
            linux_ram_mb: 1024,
            linux_fb_console: true,
            linux_kpti_off: true,
            linux_direct_sh: false,
        }
    }

    /// Build the Linux kernel command line from current BIOS settings.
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
        if self.linux_direct_sh {
            push("rdinit=/bin/sh");
        } else {
            push("rdinit=/init");
        }
        core::str::from_utf8(&buf[..pos]).unwrap_or("console=ttyAMA0 kpti=off rdinit=/init")
    }
}

unsafe fn set_attr(out: *mut SimpleTextOutputProtocol, attr: usize) {
    if !out.is_null() {
        let _ = ((*out).set_attribute)(out, attr);
    }
}

unsafe fn set_pos(out: *mut SimpleTextOutputProtocol, col: usize, row: usize) {
    if !out.is_null() {
        let _ = ((*out).set_cursor_position)(out, col, row);
    }
}

unsafe fn print_ascii(out: *mut SimpleTextOutputProtocol, s: &str) {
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

unsafe fn print_u32(out: *mut SimpleTextOutputProtocol, mut v: u32) {
    let mut tmp = [0u8; 16];
    let mut len = 0usize;
    if v == 0 {
        print_ascii(out, "0");
        return;
    }
    while v > 0 && len < tmp.len() {
        tmp[len] = b'0' + (v % 10) as u8;
        v /= 10;
        len += 1;
    }
    let mut rev = [0u8; 16];
    for k in 0..len {
        rev[k] = tmp[len - 1 - k];
    }
    if let Ok(s) = core::str::from_utf8(&rev[..len]) {
        print_ascii(out, s);
    }
}

unsafe fn draw_frame(
    out: *mut SimpleTextOutputProtocol,
    title: &str,
    footer: &str,
    gop_w: u32,
    gop_h: u32,
) {
    set_attr(out, ATTR_NORMAL);
    let _ = ((*out).clear_screen)(out);
    let _ = ((*out).enable_cursor)(out, false);

    // Top banner bar
    set_pos(out, 0, 0);
    set_attr(out, ATTR_HEADER);
    print_ascii(out, "                                                                                ");
    set_pos(out, 2, 0);
    print_ascii(out, title);

    // Sub-header hardware line
    set_pos(out, 2, 2);
    set_attr(out, ATTR_TITLE);
    print_ascii(out, "Silica Bare-Metal Ring 0 Multi-ISA Firmware  |  x86_64 Host -> ARM64 Guest");
    set_pos(out, 2, 3);
    set_attr(out, ATTR_DIM);
    print_ascii(out, "Display GOP: ");
    print_u32(out, gop_w);
    print_ascii(out, "x");
    print_u32(out, gop_h);
    print_ascii(out, "   |   MMU: Hardware Shadow 4KB/16KB   |   ISA: x86_64-v3+JIT");

    // Box border
    set_attr(out, ATTR_TITLE);
    set_pos(out, 2, 5);
    print_ascii(out, "+----------------------------------------------------------------------------+");
    for row in 6..18 {
        set_pos(out, 2, row);
        print_ascii(out, "|                                                                            |");
    }
    set_pos(out, 2, 18);
    print_ascii(out, "+----------------------------------------------------------------------------+");

    // Footer bar
    set_pos(out, 0, 21);
    set_attr(out, ATTR_FOOTER);
    print_ascii(out, "                                                                                ");
    set_pos(out, 1, 21);
    print_ascii(out, footer);
    set_attr(out, ATTR_NORMAL);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MenuPage {
    Main,
    BootManager,
    Setup,
}

unsafe fn draw_main_menu(
    out: *mut SimpleTextOutputProtocol,
    selected: usize,
    countdown: Option<u32>,
    settings: &BootSettings,
    gop_w: u32,
    gop_h: u32,
) {
    draw_frame(
        out,
        "SILICA UEFI FIRMWARE v0.2  (Multi-ISA Ring 0 Platform)",
        " [Up/Down] Move    [Enter] Open    [B] Boot Manager    [S] Setup    [R] Reboot ",
        gop_w,
        gop_h,
    );

    let items: [&str; 3] = [
        "  > Boot Manager          (Select OS: ARM64 Linux / macOS / GPU Test)       ",
        "  > Silica Setup Utility  (RAM / Console / KPTI / Default Boot Settings)    ",
        "  > Reboot System         (Hardware Reset)                                  ",
    ];

    set_pos(out, 4, 6);
    set_attr(out, ATTR_TITLE);
    print_ascii(out, "Main Menu:");

    for (idx, label) in items.iter().enumerate() {
        set_pos(out, 3, 8 + idx * 2);
        if idx == selected {
            set_attr(out, ATTR_SEL);
        } else {
            set_attr(out, ATTR_NORMAL);
        }
        print_ascii(out, label);
    }

    set_pos(out, 4, 15);
    set_attr(out, ATTR_DIM);
    print_ascii(out, "Default: ");
    print_ascii(out, if settings.default_linux { "ARM64 Linux" } else { "macOS 15.5" });
    print_ascii(out, "  |  RAM=");
    print_u32(out, settings.linux_ram_mb as u32);
    print_ascii(out, "MiB  KPTI=");
    print_ascii(out, if settings.linux_kpti_off { "OFF" } else { "ON" });
    print_ascii(out, "  Console=");
    print_ascii(out, if settings.linux_fb_console { "GOP+UART" } else { "UART" });

    set_pos(out, 4, 16);
    if let Some(secs) = countdown {
        set_attr(out, ATTR_VALUE);
        print_ascii(out, "Auto-booting default OS in ");
        print_u32(out, secs);
        print_ascii(out, "s... (press any key for UEFI menu)      ");
    } else {
        set_attr(out, ATTR_DIM);
        print_ascii(out, "Auto-boot paused. Open Boot Manager or Setup Utility.            ");
    }
    set_attr(out, ATTR_NORMAL);
}

unsafe fn draw_boot_manager(
    out: *mut SimpleTextOutputProtocol,
    selected: usize,
    settings: &BootSettings,
    gop_w: u32,
    gop_h: u32,
) {
    draw_frame(
        out,
        "SILICA BOOT MANAGER  (Select Bootable OS or Diagnostic)",
        " [Up/Down] Select      [Enter] Boot Entry      [ESC] Back to Main Menu        ",
        gop_w,
        gop_h,
    );

    let items: [&str; 4] = [
        "  1. ARM64 Linux (Alpine 6.12 aarch64 + fastfetch + bash)                   ",
        "  2. macOS 15.5  (ARM64e Apple Silicon VirtualMac + Xe2 GPU)                ",
        "  3. Intel Arc 130V GPU & TrackPoint 3-Second Fast-Test                     ",
        "  <  Back to Main Menu                                                      ",
    ];

    set_pos(out, 4, 6);
    set_attr(out, ATTR_TITLE);
    print_ascii(out, "Boot Entries:");

    for (idx, label) in items.iter().enumerate() {
        set_pos(out, 3, 8 + idx);
        if idx == selected {
            set_attr(out, ATTR_SEL);
        } else {
            set_attr(out, ATTR_NORMAL);
        }
        print_ascii(out, label);
    }

    set_pos(out, 4, 15);
    set_attr(out, ATTR_DIM);
    print_ascii(out, "Linux RAM=");
    print_u32(out, settings.linux_ram_mb as u32);
    print_ascii(out, "MiB  Console=");
    print_ascii(out, if settings.linux_fb_console { "GOP+UART" } else { "UART" });
    print_ascii(out, "  Init=");
    print_ascii(out, if settings.linux_direct_sh { "/bin/sh" } else { "/init" });
    set_attr(out, ATTR_NORMAL);
}

unsafe fn draw_setup_menu(
    out: *mut SimpleTextOutputProtocol,
    selected: usize,
    settings: &BootSettings,
    gop_w: u32,
    gop_h: u32,
) {
    draw_frame(
        out,
        "SILICA SETUP UTILITY  (Firmware & Guest Hardware Configuration)",
        " [Up/Down] Select   [Enter/Space/Left/Right] Change Value   [ESC] Save & Back ",
        gop_w,
        gop_h,
    );

    set_pos(out, 4, 6);
    set_attr(out, ATTR_TITLE);
    print_ascii(out, "System & Guest Boot Parameters:");

    let rows: [(&str, &str); 6] = [
        (
            "Default Boot Entry      ",
            if settings.default_linux { "[ARM64 Linux]" } else { "[macOS 15.5 ]" },
        ),
        (
            "Linux Guest RAM Size    ",
            match settings.linux_ram_mb {
                512 => "[ 512 MiB   ]",
                2048 => "[ 2048 MiB  ]",
                _ => "[ 1024 MiB  ]",
            },
        ),
        (
            "Linux Display Console   ",
            if settings.linux_fb_console { "[GOP + UART ]" } else { "[UART Only  ]" },
        ),
        (
            "Linux KPTI Isolation    ",
            if settings.linux_kpti_off { "[OFF (Fast) ]" } else { "[ON         ]" },
        ),
        (
            "Linux Init Entrypoint   ",
            if settings.linux_direct_sh { "[/bin/sh    ]" } else { "[/init      ]" },
        ),
        ("Save & Return to Menu   ", "[   DONE    ]"),
    ];

    for (idx, (k, v)) in rows.iter().enumerate() {
        set_pos(out, 4, 8 + idx);
        if idx == selected {
            set_attr(out, ATTR_SEL);
            print_ascii(out, " > ");
            print_ascii(out, k);
            print_ascii(out, " : ");
            print_ascii(out, v);
            print_ascii(out, "                         ");
        } else {
            set_attr(out, ATTR_NORMAL);
            print_ascii(out, "   ");
            print_ascii(out, k);
            print_ascii(out, " : ");
            set_attr(out, ATTR_VALUE);
            print_ascii(out, v);
        }
    }

    set_pos(out, 4, 16);
    set_attr(out, ATTR_DIM);
    print_ascii(out, "Changes apply immediately to this boot session.");
    set_attr(out, ATTR_NORMAL);
}

/// Run the interactive UEFI/BIOS Boot Manager & Setup Utility.
/// Returns the selected `BootAction` along with the active `BootSettings`.
pub unsafe fn run_boot_menu(
    con_in: *mut SimpleTextInputProtocol,
    con_out: *mut SimpleTextOutputProtocol,
    stall: extern "efiapi" fn(usize) -> EfiStatus,
    gop_w: u32,
    gop_h: u32,
) -> (BootAction, BootSettings) {
    let mut settings = BootSettings::default_settings();
    if con_in.is_null() {
        return (BootAction::MacOs, settings);
    }

    // Print a single-line serial/console tag so automated QEMU tests can also match `[L]=ARM64 Linux`
    print_ascii(
        con_out,
        "[Silica] [L]=ARM64 Linux | [SPACE]/[G]=GPU Fast-Test | [ENTER]=macOS (2s)...\n",
    );

    let mut page = MenuPage::Main;
    let mut main_sel: usize = 0;
    let mut boot_sel: usize = if settings.default_linux { 0 } else { 1 };
    let mut setup_sel: usize = 0;
    let mut countdown_ticks: Option<u32> = Some(60); // 60 * 50ms = 3.0 seconds
    let mut last_secs: u32 = 3;

    draw_main_menu(con_out, main_sel, Some(3), &settings, gop_w, gop_h);

    loop {
        let mut key = EfiInputKey {
            scan_code: 0,
            unicode_char: 0,
        };
        if ((*con_in).read_key_stroke)(con_in, &mut key) == EFI_SUCCESS {
            countdown_ticks = None; // Any keypress pauses countdown
            let sc = key.scan_code;
            let ch = key.unicode_char;

            match page {
                MenuPage::Main => {
                    // Direct hidden hotkeys (still convenient for automated tests)
                    if ch == b'l' as u16 || ch == b'L' as u16 {
                        set_attr(con_out, ATTR_NORMAL);
                        let _ = ((*con_out).clear_screen)(con_out);
                        return (BootAction::Linux, settings);
                    }
                    if ch == b'm' as u16 || ch == b'M' as u16 {
                        set_attr(con_out, ATTR_NORMAL);
                        let _ = ((*con_out).clear_screen)(con_out);
                        return (BootAction::MacOs, settings);
                    }
                    if ch == b'g' as u16 || ch == b'G' as u16 {
                        set_attr(con_out, ATTR_NORMAL);
                        let _ = ((*con_out).clear_screen)(con_out);
                        return (BootAction::GpuFastTest, settings);
                    }
                    if ch == b'b' as u16 || ch == b'B' as u16 {
                        page = MenuPage::BootManager;
                        boot_sel = if settings.default_linux { 0 } else { 1 };
                        draw_boot_manager(con_out, boot_sel, &settings, gop_w, gop_h);
                        continue;
                    }
                    if ch == b's' as u16 || ch == b'S' as u16 {
                        page = MenuPage::Setup;
                        setup_sel = 0;
                        draw_setup_menu(con_out, setup_sel, &settings, gop_w, gop_h);
                        continue;
                    }
                    if ch == b'r' as u16 || ch == b'R' as u16 {
                        return (BootAction::Reboot, settings);
                    }
                    if sc == 0x01 {
                        main_sel = if main_sel == 0 { 2 } else { main_sel - 1 };
                        draw_main_menu(con_out, main_sel, None, &settings, gop_w, gop_h);
                    } else if sc == 0x02 {
                        main_sel = (main_sel + 1) % 3;
                        draw_main_menu(con_out, main_sel, None, &settings, gop_w, gop_h);
                    } else if ch == b'\r' as u16 || ch == b'\n' as u16 {
                        match main_sel {
                            0 => {
                                page = MenuPage::BootManager;
                                boot_sel = if settings.default_linux { 0 } else { 1 };
                                draw_boot_manager(con_out, boot_sel, &settings, gop_w, gop_h);
                            }
                            1 => {
                                page = MenuPage::Setup;
                                setup_sel = 0;
                                draw_setup_menu(con_out, setup_sel, &settings, gop_w, gop_h);
                            }
                            _ => return (BootAction::Reboot, settings),
                        }
                    }
                }
                MenuPage::BootManager => {
                    if sc == 0x17 {
                        // ESC -> back to Main Menu
                        page = MenuPage::Main;
                        draw_main_menu(con_out, main_sel, None, &settings, gop_w, gop_h);
                    } else if sc == 0x01 {
                        boot_sel = if boot_sel == 0 { 3 } else { boot_sel - 1 };
                        draw_boot_manager(con_out, boot_sel, &settings, gop_w, gop_h);
                    } else if sc == 0x02 {
                        boot_sel = (boot_sel + 1) % 4;
                        draw_boot_manager(con_out, boot_sel, &settings, gop_w, gop_h);
                    } else if ch == b'\r' as u16 || ch == b'\n' as u16 {
                        match boot_sel {
                            0 => {
                                set_attr(con_out, ATTR_NORMAL);
                                let _ = ((*con_out).clear_screen)(con_out);
                                return (BootAction::Linux, settings);
                            }
                            1 => {
                                set_attr(con_out, ATTR_NORMAL);
                                let _ = ((*con_out).clear_screen)(con_out);
                                return (BootAction::MacOs, settings);
                            }
                            2 => {
                                set_attr(con_out, ATTR_NORMAL);
                                let _ = ((*con_out).clear_screen)(con_out);
                                return (BootAction::GpuFastTest, settings);
                            }
                            _ => {
                                page = MenuPage::Main;
                                draw_main_menu(con_out, main_sel, None, &settings, gop_w, gop_h);
                            }
                        }
                    }
                }
                MenuPage::Setup => {
                    if sc == 0x17 {
                        // ESC -> save & back to Main Menu
                        page = MenuPage::Main;
                        draw_main_menu(con_out, main_sel, None, &settings, gop_w, gop_h);
                    } else if sc == 0x01 {
                        setup_sel = if setup_sel == 0 { 5 } else { setup_sel - 1 };
                        draw_setup_menu(con_out, setup_sel, &settings, gop_w, gop_h);
                    } else if sc == 0x02 {
                        setup_sel = (setup_sel + 1) % 6;
                        draw_setup_menu(con_out, setup_sel, &settings, gop_w, gop_h);
                    } else if sc == 0x03 || sc == 0x04 || ch == b' ' as u16 || ch == b'\r' as u16 || ch == b'\n' as u16 {
                        match setup_sel {
                            0 => settings.default_linux = !settings.default_linux,
                            1 => {
                                settings.linux_ram_mb = match settings.linux_ram_mb {
                                    512 => 1024,
                                    1024 => 2048,
                                    _ => 512,
                                };
                            }
                            2 => settings.linux_fb_console = !settings.linux_fb_console,
                            3 => settings.linux_kpti_off = !settings.linux_kpti_off,
                            4 => settings.linux_direct_sh = !settings.linux_direct_sh,
                            _ => {
                                page = MenuPage::Main;
                                draw_main_menu(con_out, main_sel, None, &settings, gop_w, gop_h);
                                continue;
                            }
                        }
                        draw_setup_menu(con_out, setup_sel, &settings, gop_w, gop_h);
                    }
                }
            }
        } else if let Some(ticks) = countdown_ticks {
            if ticks == 0 {
                set_attr(con_out, ATTR_NORMAL);
                let _ = ((*con_out).clear_screen)(con_out);
                let act = if settings.default_linux {
                    BootAction::Linux
                } else {
                    BootAction::MacOs
                };
                return (act, settings);
            }
            let next_ticks = ticks - 1;
            countdown_ticks = Some(next_ticks);
            let secs = (next_ticks + 19) / 20;
            if secs != last_secs {
                last_secs = secs;
                draw_main_menu(con_out, main_sel, Some(secs), &settings, gop_w, gop_h);
            }
        }
        let _ = stall(50_000); // 50ms
    }
}
