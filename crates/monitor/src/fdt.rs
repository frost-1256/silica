//! Clean-room `#![no_std]` Flattened Device Tree (FDT / DTB v17) builder and
//! ARM64 Linux `Image` header parser for bare-metal ARM64 Linux booting in Silica.

pub const FDT_MAGIC: u32 = 0xD00D_FEED;
pub const FDT_VERSION: u32 = 17;
pub const FDT_LAST_COMP_VERSION: u32 = 16;

const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_END: u32 = 9;

pub const ARM64_IMAGE_MAGIC: u32 = 0x644D_5241; // "ARM\x64"

/// Parsed 64-byte ARM64 Linux `Image` header (`Documentation/arch/arm64/booting.rst`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arm64ImageHeader {
    pub code0: u32,
    pub code1: u32,
    pub text_offset: u64,
    pub image_size: u64,
    pub flags: u64,
}

impl Arm64ImageHeader {
    /// Parse an uncompressed ARM64 Linux `Image` header.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 64 {
            return None;
        }
        let magic = u32::from_le_bytes(bytes[0x38..0x3C].try_into().ok()?);
        if magic != ARM64_IMAGE_MAGIC {
            return None;
        }
        let code0 = u32::from_le_bytes(bytes[0x00..0x04].try_into().ok()?);
        let code1 = u32::from_le_bytes(bytes[0x04..0x08].try_into().ok()?);
        let text_offset = u64::from_le_bytes(bytes[0x08..0x10].try_into().ok()?);
        let image_size = u64::from_le_bytes(bytes[0x10..0x18].try_into().ok()?);
        let flags = u64::from_le_bytes(bytes[0x18..0x20].try_into().ok()?);
        Some(Self {
            code0,
            code1,
            text_offset: if image_size == 0 { 0x80000 } else { text_offset },
            image_size: if image_size == 0 { bytes.len() as u64 } else { image_size },
            flags,
        })
    }

    /// Returns `true` if the buffer starts with a gzip header (`vmlinuz` compressed).
    #[inline]
    pub fn is_gzip(bytes: &[u8]) -> bool {
        bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B
    }
}

/// Configuration for generating an ARM64 Linux Flattened Device Tree Blob (`.dtb`).
#[derive(Debug, Clone, Copy)]
pub struct LinuxDtbConfig<'a> {
    pub ram_base: u64,
    pub ram_size: u64,
    pub initrd_start: u64,
    pub initrd_end: u64,
    pub bootargs: &'a str,
    pub model: &'a str,
    pub cpu_name: &'a str,
    pub cpu_compatible: &'a str,
    pub fb_base: u64,
    pub fb_width: u32,
    pub fb_height: u32,
    pub fb_stride: u32,
}

/// Minimal `#![no_std]` Flattened Device Tree builder (struct + strings + header).
pub struct FdtBuilder {
    struct_buf: [u8; 8192],
    struct_len: usize,
    str_buf: [u8; 2048],
    str_len: usize,
    overflow: bool,
}

impl FdtBuilder {
    pub const fn new() -> Self {
        Self {
            struct_buf: [0; 8192],
            struct_len: 0,
            str_buf: [0; 2048],
            str_len: 0,
            overflow: false,
        }
    }

    fn push_u32(&mut self, v: u32) {
        if self.struct_len + 4 > self.struct_buf.len() {
            self.overflow = true;
            return;
        }
        self.struct_buf[self.struct_len..self.struct_len + 4].copy_from_slice(&v.to_be_bytes());
        self.struct_len += 4;
    }

    fn push_bytes_padded(&mut self, data: &[u8]) {
        let padded = (data.len() + 3) & !3;
        if self.struct_len + padded > self.struct_buf.len() {
            self.overflow = true;
            return;
        }
        self.struct_buf[self.struct_len..self.struct_len + data.len()].copy_from_slice(data);
        for b in &mut self.struct_buf[self.struct_len + data.len()..self.struct_len + padded] {
            *b = 0;
        }
        self.struct_len += padded;
    }

    fn intern_str(&mut self, s: &str) -> u32 {
        let bytes = s.as_bytes();
        // Reuse identical string if already present in dt_strings
        let mut pos = 0usize;
        while pos < self.str_len {
            let start = pos;
            while pos < self.str_len && self.str_buf[pos] != 0 {
                pos += 1;
            }
            if &self.str_buf[start..pos] == bytes {
                return start as u32;
            }
            pos += 1;
        }
        let off = self.str_len;
        if off + bytes.len() + 1 > self.str_buf.len() {
            self.overflow = true;
            return 0;
        }
        self.str_buf[off..off + bytes.len()].copy_from_slice(bytes);
        self.str_buf[off + bytes.len()] = 0;
        self.str_len = off + bytes.len() + 1;
        off as u32
    }

    pub fn begin_node(&mut self, name: &str) {
        self.push_u32(FDT_BEGIN_NODE);
        let bytes = name.as_bytes();
        let total = bytes.len() + 1;
        let padded = (total + 3) & !3;
        if self.struct_len + padded > self.struct_buf.len() {
            self.overflow = true;
            return;
        }
        self.struct_buf[self.struct_len..self.struct_len + bytes.len()].copy_from_slice(bytes);
        for b in &mut self.struct_buf[self.struct_len + bytes.len()..self.struct_len + padded] {
            *b = 0;
        }
        self.struct_len += padded;
    }

    pub fn end_node(&mut self) {
        self.push_u32(FDT_END_NODE);
    }

    pub fn prop_raw(&mut self, name: &str, data: &[u8]) {
        let name_off = self.intern_str(name);
        self.push_u32(FDT_PROP);
        self.push_u32(data.len() as u32);
        self.push_u32(name_off);
        self.push_bytes_padded(data);
    }

    pub fn prop_empty(&mut self, name: &str) {
        self.prop_raw(name, &[]);
    }

    pub fn prop_u32(&mut self, name: &str, v: u32) {
        self.prop_raw(name, &v.to_be_bytes());
    }

    pub fn prop_u64(&mut self, name: &str, v: u64) {
        self.prop_raw(name, &v.to_be_bytes());
    }

    pub fn prop_u32_array(&mut self, name: &str, vals: &[u32]) {
        let mut tmp = [0u8; 256];
        let n = vals.len() * 4;
        if n > tmp.len() {
            self.overflow = true;
            return;
        }
        for (i, &v) in vals.iter().enumerate() {
            tmp[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
        }
        self.prop_raw(name, &tmp[..n]);
    }

    pub fn prop_u64_array(&mut self, name: &str, vals: &[u64]) {
        let mut tmp = [0u8; 64];
        let n = vals.len() * 8;
        if n > tmp.len() {
            self.overflow = true;
            return;
        }
        for (i, &v) in vals.iter().enumerate() {
            tmp[i * 8..i * 8 + 8].copy_from_slice(&v.to_be_bytes());
        }
        self.prop_raw(name, &tmp[..n]);
    }

    pub fn prop_str(&mut self, name: &str, val: &str) {
        let mut tmp = [0u8; 512];
        let b = val.as_bytes();
        if b.len() + 1 > tmp.len() {
            self.overflow = true;
            return;
        }
        tmp[..b.len()].copy_from_slice(b);
        tmp[b.len()] = 0;
        self.prop_raw(name, &tmp[..b.len() + 1]);
    }

    pub fn prop_str_list(&mut self, name: &str, vals: &[&str]) {
        let mut tmp = [0u8; 256];
        let mut pos = 0usize;
        for &s in vals {
            let b = s.as_bytes();
            if pos + b.len() + 1 > tmp.len() {
                self.overflow = true;
                return;
            }
            tmp[pos..pos + b.len()].copy_from_slice(b);
            tmp[pos + b.len()] = 0;
            pos += b.len() + 1;
        }
        self.prop_raw(name, &tmp[..pos]);
    }

    /// Finalize the DTB into `dst` and return its exact byte size.
    pub fn finish(&mut self, dst: &mut [u8]) -> Option<usize> {
        self.push_u32(FDT_END);
        if self.overflow {
            return None;
        }
        const HEADER_SIZE: usize = 40;
        const RSVMAP_SIZE: usize = 16; // single zero terminator entry (u64 addr=0, u64 size=0)
        let off_mem_rsvmap = HEADER_SIZE;
        let off_dt_struct = off_mem_rsvmap + RSVMAP_SIZE;
        let off_dt_strings = off_dt_struct + self.struct_len;
        let totalsize = (off_dt_strings + self.str_len + 7) & !7;
        if totalsize > dst.len() {
            return None;
        }

        let header = [
            FDT_MAGIC,
            totalsize as u32,
            off_dt_struct as u32,
            off_dt_strings as u32,
            off_mem_rsvmap as u32,
            FDT_VERSION,
            FDT_LAST_COMP_VERSION,
            0, // boot_cpuid_phys
            self.str_len as u32,
            self.struct_len as u32,
        ];
        for (i, w) in header.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        dst[off_mem_rsvmap..off_dt_struct].fill(0);
        dst[off_dt_struct..off_dt_strings].copy_from_slice(&self.struct_buf[..self.struct_len]);
        dst[off_dt_strings..off_dt_strings + self.str_len]
            .copy_from_slice(&self.str_buf[..self.str_len]);
        dst[off_dt_strings + self.str_len..totalsize].fill(0);
        Some(totalsize)
    }
}

fn fmt_hex_node<'a>(prefix: &'a str, addr: u64, out: &'a mut [u8; 48]) -> &'a str {
    let pb = prefix.as_bytes();
    let mut pos = pb.len().min(out.len());
    out[..pos].copy_from_slice(&pb[..pos]);
    let mut started = false;
    for shift in (0..16).rev() {
        let nib = ((addr >> (shift * 4)) & 0xF) as u8;
        if nib != 0 || started || shift == 0 {
            started = true;
            if pos < out.len() {
                out[pos] = if nib < 10 { b'0' + nib } else { b'a' + (nib - 10) };
                pos += 1;
            }
        }
    }
    core::str::from_utf8(&out[..pos]).unwrap_or(prefix)
}

/// Build a complete, bootable ARM64 Linux DTB matching Silica's virtual hardware map:
/// - GICv3: GICD @ `0x1000_0000` (64 KiB), GICR @ `0x1001_0000` (4 MiB)
/// - PL011 UART @ `0x0900_0000` (4 KiB, SPI 1 = INTID 33)
/// - ARMv8 Generic Timer (PPI 29/30/27/26)
/// - PSCI 1.0 via HVC
/// - Optional UEFI GOP `simple-framebuffer`
pub fn build_arm64_linux_dtb(dst: &mut [u8], cfg: &LinuxDtbConfig<'_>) -> Option<usize> {
    const PHANDLE_GIC: u32 = 1;
    const PHANDLE_CLK: u32 = 2;

    let mut b = FdtBuilder::new();
    b.begin_node("");
    b.prop_str("model", cfg.model);
    if !cfg.cpu_name.is_empty() {
        b.prop_str("silica,cpu-name", cfg.cpu_name);
    }
    b.prop_str_list("compatible", &["silica,arm64-virt", "linux,dummy-virt"]);
    b.prop_u32("#address-cells", 2);
    b.prop_u32("#size-cells", 2);
    b.prop_u32("interrupt-parent", PHANDLE_GIC);

    // /chosen
    b.begin_node("chosen");
    b.prop_str("bootargs", cfg.bootargs);
    b.prop_str("stdout-path", "/pl011@9000000");
    if cfg.initrd_start != 0 && cfg.initrd_end > cfg.initrd_start {
        b.prop_u64("linux,initrd-start", cfg.initrd_start);
        b.prop_u64("linux,initrd-end", cfg.initrd_end);
    }
    if cfg.fb_base != 0 && cfg.fb_width > 0 && cfg.fb_height > 0 && cfg.fb_stride > 0 {
        let fb_size = (cfg.fb_stride as u64).saturating_mul(cfg.fb_height as u64);
        let mut fb_name_buf = [0u8; 48];
        let fb_name = fmt_hex_node("framebuffer@", cfg.fb_base, &mut fb_name_buf);
        b.prop_u32("#address-cells", 2);
        b.prop_u32("#size-cells", 2);
        b.prop_empty("ranges");
        b.begin_node(fb_name);
        b.prop_str("compatible", "simple-framebuffer");
        b.prop_u64_array("reg", &[cfg.fb_base, fb_size]);
        b.prop_u32("width", cfg.fb_width);
        b.prop_u32("height", cfg.fb_height);
        b.prop_u32("stride", cfg.fb_stride);
        b.prop_str("format", "x8r8g8b8");
        b.end_node();
    }
    b.end_node();

    // /memory@<ram_base>
    let mut mem_name_buf = [0u8; 48];
    let mem_name = fmt_hex_node("memory@", cfg.ram_base, &mut mem_name_buf);
    b.begin_node(mem_name);
    b.prop_str("device_type", "memory");
    b.prop_u64_array("reg", &[cfg.ram_base, cfg.ram_size]);
    b.end_node();

    // /cpus
    b.begin_node("cpus");
    b.prop_u32("#address-cells", 1);
    b.prop_u32("#size-cells", 0);
    b.begin_node("cpu@0");
    b.prop_str("device_type", "cpu");
    b.prop_str("compatible", cfg.cpu_compatible);
    b.prop_u32("reg", 0);
    b.prop_str("enable-method", "psci");
    b.end_node();
    b.end_node();

    // /psci
    b.begin_node("psci");
    b.prop_str_list("compatible", &["arm,psci-1.0", "arm,psci-0.2"]);
    b.prop_str("method", "hvc");
    b.end_node();

    // /apb-pclk (24 MHz fixed clock for PL011)
    b.begin_node("apb-pclk");
    b.prop_u32("phandle", PHANDLE_CLK);
    b.prop_str("compatible", "fixed-clock");
    b.prop_u32("#clock-cells", 0);
    b.prop_u32("clock-frequency", 24_000_000);
    b.prop_str("clock-output-names", "clk24mhz");
    b.end_node();

    // /intc@10000000 (ARM GICv3 matching monitor/src/mmu.rs)
    b.begin_node("intc@10000000");
    b.prop_u32("phandle", PHANDLE_GIC);
    b.prop_str("compatible", "arm,gic-v3");
    b.prop_u32("#interrupt-cells", 3);
    b.prop_u32("#address-cells", 2);
    b.prop_u32("#size-cells", 2);
    b.prop_empty("interrupt-controller");
    b.prop_u64_array("reg", &[0x1000_0000, 0x0001_0000, 0x1001_0000, 0x0040_0000]);
    b.end_node();

    // /timer (ARMv8 Generic Timer)
    b.begin_node("timer");
    b.prop_str("compatible", "arm,armv8-timer");
    b.prop_empty("always-on");
    // <GIC_PPI=1, irq_num, IRQ_TYPE_LEVEL_LOW=8 or LEVEL_HIGH=4>
    // PPI 13 (INTID 29), PPI 14 (INTID 30), PPI 11 (INTID 27, virt), PPI 10 (INTID 26, hyp)
    b.prop_u32_array(
        "interrupts",
        &[1, 13, 0x04, 1, 14, 0x04, 1, 11, 0x04, 1, 10, 0x04],
    );
    b.end_node();

    // /pl011@9000000 (PL011 UART bridged to COM1 + GOP console)
    b.begin_node("pl011@9000000");
    b.prop_str_list("compatible", &["arm,pl011", "arm,primecell"]);
    b.prop_u64_array("reg", &[0x0900_0000, 0x1000]);
    b.prop_u32_array("interrupts", &[0, 1, 4]); // SPI 1 -> INTID 33
    b.prop_u32_array("clocks", &[PHANDLE_CLK, PHANDLE_CLK]);
    b.prop_str_list("clock-names", &["uartclk", "apb_pclk"]);
    b.end_node();

    // /pcie@40000000 (Generic PCIe ECAM exposing Silica's VirtIO-Blk/Net/Input devices)
    b.begin_node("pcie@40000000");
    b.prop_str("compatible", "pci-host-ecam-generic");
    b.prop_str("device_type", "pci");
    b.prop_u32("#address-cells", 3);
    b.prop_u32("#size-cells", 2);
    b.prop_u32("#interrupt-cells", 1);
    b.prop_u32_array("bus-range", &[0, 0]);
    b.prop_u64_array("reg", &[0x4000_0000, 0x0010_0000]);
    // 32-bit non-prefetchable MMIO window at 0x7800_0000..0x7900_0000 (VirtIO BAR0s)
    b.prop_u32_array(
        "ranges",
        &[0x0200_0000, 0, 0x7800_0000, 0, 0x7800_0000, 0, 0x0100_0000],
    );
    b.prop_u32_array("interrupt-map-mask", &[0xF800, 0, 0, 0x7]);
    // Bus 0 dev 1..4 INTA -> GICv3 SPI 33..36 (INTID 65..68)
    b.prop_u32_array(
        "interrupt-map",
        &[
            0x0800, 0, 0, 1, PHANDLE_GIC, 0, 0, 0, 33, 4, // 00:01.0 virtio-blk  (INTID 65)
            0x1000, 0, 0, 1, PHANDLE_GIC, 0, 0, 0, 34, 4, // 00:02.0 virtio-net  (INTID 66)
            0x1800, 0, 0, 1, PHANDLE_GIC, 0, 0, 0, 35, 4, // 00:03.0 virtio-kbd  (INTID 67)
            0x2000, 0, 0, 1, PHANDLE_GIC, 0, 0, 0, 36, 4, // 00:04.0 virtio-mouse(INTID 68)
        ],
    );
    b.prop_empty("dma-coherent");
    b.end_node();

    b.end_node();
    b.finish(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_valid_arm64_linux_dtb_and_parses_image_header() {
        let mut dtb = [0u8; 4096];
        let cfg = LinuxDtbConfig {
            ram_base: 0x2_0000_0000,
            ram_size: 0x4000_0000,
            initrd_start: 0x2_0400_0000,
            initrd_end: 0x2_0480_0000,
            bootargs: "console=ttyAMA0 earlycon=pl011,0x09000000 rdinit=/init",
            model: "Silica VirtualMac (Apple M1)",
            cpu_name: "Apple M1",
            cpu_compatible: "apple,firestorm",
            fb_base: 0x0000_0000_8000_0000,
            fb_width: 1920,
            fb_height: 1200,
            fb_stride: 7680,
        };
        let len = build_arm64_linux_dtb(&mut dtb, &cfg).expect("DTB build failed");
        assert!(len > 256 && len <= dtb.len());
        assert_eq!(u32::from_be_bytes(dtb[0..4].try_into().unwrap()), FDT_MAGIC);
        assert_eq!(u32::from_be_bytes(dtb[4..8].try_into().unwrap()) as usize, len);
        assert_eq!(u32::from_be_bytes(dtb[20..24].try_into().unwrap()), FDT_VERSION);

        // Verify key strings are embedded
        let slice = &dtb[..len];
        assert!(slice.windows(10).any(|w| w == b"arm,gic-v3"));
        assert!(slice.windows(9).any(|w| w == b"arm,pl011"));
        assert!(slice.windows(18).any(|w| w == b"simple-framebuffer"));
        assert!(slice.windows(15).any(|w| w == b"console=ttyAMA0"));

        // Verify ARM64 Image header parser
        let mut hdr = [0u8; 64];
        hdr[0x08..0x10].copy_from_slice(&0x0000_0000_0008_0000u64.to_le_bytes());
        hdr[0x10..0x18].copy_from_slice(&0x0000_0000_0180_0000u64.to_le_bytes());
        hdr[0x38..0x3C].copy_from_slice(&ARM64_IMAGE_MAGIC.to_le_bytes());
        let parsed = Arm64ImageHeader::parse(&hdr).expect("Image header parse failed");
        assert_eq!(parsed.text_offset, 0x80000);
        assert_eq!(parsed.image_size, 0x1800000);
    }
}
