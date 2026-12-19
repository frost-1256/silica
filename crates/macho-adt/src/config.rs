//! OpenCore-style `config.toml` parser and binary Mach-O kernel patch engine (`no_std`).

pub const MAX_PATCHES: usize = 16;
pub const MAX_PATCH_BYTES: usize = 64;
pub const MAX_KEXTS: usize = 16;

#[derive(Clone, Copy)]
pub struct KernelPatch {
    pub find: [u8; MAX_PATCH_BYTES],
    pub replace: [u8; MAX_PATCH_BYTES],
    pub find_len: usize,
    pub replace_len: usize,
    pub enabled: bool,
}

impl KernelPatch {
    pub const EMPTY: Self = Self {
        find: [0; MAX_PATCH_BYTES],
        replace: [0; MAX_PATCH_BYTES],
        find_len: 0,
        replace_len: 0,
        enabled: false,
    };
}

#[derive(Clone, Copy)]
pub struct KextEntry {
    pub path: [u8; 96],
    pub path_len: usize,
    pub enabled: bool,
}

impl KextEntry {
    pub const EMPTY: Self = Self {
        path: [0; 96],
        path_len: 0,
        enabled: false,
    };
}

pub struct BootConfig {
    pub boot_args: [u8; 256],
    pub boot_args_len: usize,
    pub patches: [KernelPatch; MAX_PATCHES],
    pub patch_count: usize,
    pub kexts: [KextEntry; MAX_KEXTS],
    pub kext_count: usize,
}

impl BootConfig {
    pub const fn new() -> Self {
        Self {
            boot_args: [0; 256],
            boot_args_len: 0,
            patches: [KernelPatch::EMPTY; MAX_PATCHES],
            patch_count: 0,
            kexts: [KextEntry::EMPTY; MAX_KEXTS],
            kext_count: 0,
        }
    }

    pub fn boot_args_str(&self) -> &str {
        core::str::from_utf8(&self.boot_args[..self.boot_args_len]).unwrap_or("")
    }

    /// Parse a minimal OpenCore-style `config.toml` file.
    pub fn parse(text: &str) -> Self {
        let mut cfg = Self::new();
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Section {
            Root,
            Patch(usize),
            Kext(usize),
        }
        let mut section = Section::Root;

        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line == "[[patch]]" {
                if cfg.patch_count < MAX_PATCHES {
                    let idx = cfg.patch_count;
                    cfg.patches[idx].enabled = true;
                    cfg.patch_count += 1;
                    section = Section::Patch(idx);
                }
                continue;
            }
            if line == "[[kext]]" {
                if cfg.kext_count < MAX_KEXTS {
                    let idx = cfg.kext_count;
                    cfg.kexts[idx].enabled = true;
                    cfg.kext_count += 1;
                    section = Section::Kext(idx);
                }
                continue;
            }

            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            let unquoted = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(val);

            match section {
                Section::Root => {
                    if key == "boot_args" {
                        let bytes = unquoted.as_bytes();
                        let len = bytes.len().min(cfg.boot_args.len() - 1);
                        cfg.boot_args[..len].copy_from_slice(&bytes[..len]);
                        cfg.boot_args_len = len;
                    }
                }
                Section::Patch(idx) => {
                    let p = &mut cfg.patches[idx];
                    match key {
                        "find" => {
                            if let Some(n) = decode_hex(unquoted, &mut p.find) {
                                p.find_len = n;
                            }
                        }
                        "replace" => {
                            if let Some(n) = decode_hex(unquoted, &mut p.replace) {
                                p.replace_len = n;
                            }
                        }
                        "enabled" => {
                            p.enabled = unquoted == "true";
                        }
                        _ => {}
                    }
                }
                Section::Kext(idx) => {
                    let ke = &mut cfg.kexts[idx];
                    match key {
                        "path" => {
                            let bytes = unquoted.as_bytes();
                            let len = bytes.len().min(ke.path.len() - 1);
                            ke.path[..len].copy_from_slice(&bytes[..len]);
                            ke.path_len = len;
                        }
                        "enabled" => {
                            ke.enabled = unquoted == "true";
                        }
                        _ => {}
                    }
                }
            }
        }
        cfg
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex(s: &str, out: &mut [u8]) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.len() % 2 != 0 {
        return None;
    }
    let count = bytes.len() / 2;
    if count == 0 || count > out.len() {
        return None;
    }
    for i in 0..count {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(count)
}

/// Apply all enabled OpenCore-style find-and-replace binary patches to a loaded kernel image.
/// Returns the total number of matched occurrences patched.
pub fn apply_kernel_patches(image: &mut [u8], cfg: &BootConfig) -> usize {
    let mut applied = 0usize;
    for i in 0..cfg.patch_count {
        let p = &cfg.patches[i];
        if !p.enabled || p.find_len == 0 || p.find_len != p.replace_len || p.find_len > image.len()
        {
            continue;
        }
        let len = p.find_len;
        let find = &p.find[..len];
        let repl = &p.replace[..len];
        let mut pos = 0usize;
        while pos + len <= image.len() {
            if &image[pos..pos + len] == find {
                image[pos..pos + len].copy_from_slice(repl);
                applied += 1;
                pos += len;
            } else {
                pos += 1;
            }
        }
    }
    applied
}

/// Patch `AppleVirtualPlatformXART::callPlatformFunctionGated` so it skips `load()` and `save()`
/// against `AppleNVMeEAN`.
///
/// On a non-Apple NVMe controller (no `AppleNVMeEAN` service), `AppleVirtualPlatformXART::ean()`
/// calls `IOService::waitForMatchingService("AppleNVMeEAN", -1)`, sleeping forever in `Us` state
/// while `AppleKeyStore::handleOpen` -> `late_init` holds `AppleKeyStore`'s `workLoop` gate lock.
/// That deadlocks `containermanagerd_system` -> `fskitd` -> `diskarbitrationd` -> `storagekitd`
/// -> `authd` -> `RecoveryOS Agent`.
///
/// Skipping `load()` and `save()` lets `AppleVirtualPlatformXART` operate cleanly in-memory
/// without blocking on `AppleNVMeEAN`.
///
/// Returns the number of call sites patched (2 on macOS 15.5 vma2 kernelcache).
pub fn patch_avp_xart_no_ean(image: &mut [u8]) -> usize {
    // NOP = 0xd503201f -> [0x1f, 0x20, 0x03, 0xd5]
    const NOP: [u8; 4] = [0x1f, 0x20, 0x03, 0xd5];

    // AppleVirtualPlatformXART::callPlatformFunctionGated -> bl load() at +12:
    //   ldrb w8, [x19, #137]  (68 26 42 39)
    //   tbnz w8, #0, #20      (a8 00 00 37)
    //   mov  x0, x19          (e0 03 13 aa)
    //   bl   load()           (b5 fc ff 97)  -> NOP
    //   mov  w8, #1           (28 00 80 52)
    //   strb w8, [x19, #137]  (68 26 02 39)
    const LOAD_CALL: [u8; 24] = [
        0x68, 0x26, 0x42, 0x39, 0xa8, 0x00, 0x00, 0x37, 0xe0, 0x03, 0x13, 0xaa, 0xb5, 0xfc, 0xff,
        0x97, 0x28, 0x00, 0x80, 0x52, 0x68, 0x26, 0x02, 0x39,
    ];

    // AppleVirtualPlatformXART::callPlatformFunctionGated -> bl save() at +8:
    //   ldr  w23, [sp, #12]   (f7 0f 40 b9)
    //   mov  x0, x19          (e0 03 13 aa)
    //   bl   save()           (6a fd ff 97)  -> NOP
    //   mov  x0, x23          (e0 03 17 aa)
    //   ldp  x29, x30, [sp,#64](fd 7b 44 a9)
    //   ldp  x20, x19, [sp,#48](f4 4f 43 a9)
    const SAVE_CALL: [u8; 24] = [
        0xf7, 0x0f, 0x40, 0xb9, 0xe0, 0x03, 0x13, 0xaa, 0x6a, 0xfd, 0xff, 0x97, 0xe0, 0x03, 0x17,
        0xaa, 0xfd, 0x7b, 0x44, 0xa9, 0xf4, 0x4f, 0x43, 0xa9,
    ];

    let mut patched = 0usize;
    let mut pos = 0usize;
    while pos + 24 <= image.len() {
        let slice = &mut image[pos..pos + 24];
        if slice == &LOAD_CALL {
            slice[12..16].copy_from_slice(&NOP);
            patched += 1;
            pos += 24;
        } else if slice == &SAVE_CALL {
            slice[8..12].copy_from_slice(&NOP);
            patched += 1;
            pos += 24;
        } else {
            pos += 4;
        }
    }
    patched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_avp_xart_load_and_save_calls() {
        let mut img = [0u8; 96];
        let load_pat: [u8; 24] = [
            0x68, 0x26, 0x42, 0x39, 0xa8, 0x00, 0x00, 0x37, 0xe0, 0x03, 0x13, 0xaa, 0xb5, 0xfc,
            0xff, 0x97, 0x28, 0x00, 0x80, 0x52, 0x68, 0x26, 0x02, 0x39,
        ];
        let save_pat: [u8; 24] = [
            0xf7, 0x0f, 0x40, 0xb9, 0xe0, 0x03, 0x13, 0xaa, 0x6a, 0xfd, 0xff, 0x97, 0xe0, 0x03,
            0x17, 0xaa, 0xfd, 0x7b, 0x44, 0xa9, 0xf4, 0x4f, 0x43, 0xa9,
        ];
        img[8..32].copy_from_slice(&load_pat);
        img[40..64].copy_from_slice(&save_pat);
        assert_eq!(patch_avp_xart_no_ean(&mut img), 2);
        assert_eq!(&img[20..24], &[0x1f, 0x20, 0x03, 0xd5]);
        assert_eq!(&img[48..52], &[0x1f, 0x20, 0x03, 0xd5]);
        assert_eq!(patch_avp_xart_no_ean(&mut img), 0);
    }

    #[test]
    fn parses_opencore_style_config_and_applies_kernel_patch() {
        let toml = r#"
            # Silica config
            boot_args = "-v serial=3 debug=0x8 keepsyms=1"

            [[patch]]
            find = "deadbeef"
            replace = "cafebabe"
            enabled = true

            [[kext]]
            path = "\\EFI\\Silica\\Kexts\\NVMeFix.kext"
            enabled = true
        "#;
        let cfg = BootConfig::parse(toml);
        assert_eq!(cfg.boot_args_str(), "-v serial=3 debug=0x8 keepsyms=1");
        assert_eq!(cfg.patch_count, 1);
        assert_eq!(cfg.kext_count, 1);

        let mut img = [0x00, 0xDE, 0xAD, 0xBE, 0xEF, 0x99];
        let count = apply_kernel_patches(&mut img, &cfg);
        assert_eq!(count, 1);
        assert_eq!(img, [0x00, 0xCA, 0xFE, 0xBA, 0xBE, 0x99]);
    }
}
