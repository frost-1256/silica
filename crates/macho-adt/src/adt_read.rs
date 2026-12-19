//! Binary Apple DeviceTree (ADT) reader (`no_std`).
//! Walks real Apple `DeviceTree.vma2.im4p` (and synthetic ADTs) to discover
//! hardware addresses such as the PL011 UART MMIO physical base (`uart0/reg`).

#[derive(Debug, Clone, Copy)]
pub struct AdtSummary {
    pub node_count: usize,
    pub uart_phys_base: Option<u64>,
}

/// Copy an Apple DeviceTree into `dst`, clearing bit-31 iBoot template flags on all
/// property sizes AND injecting `dram-base` and `dram-size` into the `chosen` node
/// (matching Apple iBoot runtime patching required by `arm_init()`).
pub fn prepare_adt_for_boot(
    src: &[u8],
    dst: &mut [u8],
    dram_base: u64,
    dram_size: u64,
) -> Option<usize> {
    prepare_adt_for_boot_with_maps(src, dst, dram_base, dram_size, None, None)
}

/// Same as `prepare_adt_for_boot`, additionally patching `chosen/memory-map`
/// reserved slots with `RAMDisk` and/or `TrustCache` `(phys_addr, size)` entries.
pub fn prepare_adt_for_boot_with_maps(
    src: &[u8],
    dst: &mut [u8],
    dram_base: u64,
    dram_size: u64,
    ramdisk: Option<(u64, u64)>,
    trustcache: Option<(u64, u64)>,
) -> Option<usize> {
    prepare_adt_for_boot_with_maps_smp(src, dst, dram_base, dram_size, ramdisk, trustcache, 1)
}

/// Same as `prepare_adt_for_boot_with_maps`, additionally exposing up to `max_cpus`
/// CPU nodes under `/cpus` for bare-metal SMP bringup.
pub fn prepare_adt_for_boot_with_maps_smp(
    src: &[u8],
    dst: &mut [u8],
    dram_base: u64,
    dram_size: u64,
    ramdisk: Option<(u64, u64)>,
    trustcache: Option<(u64, u64)>,
    max_cpus: u32,
) -> Option<usize> {
    let mut rpos = 0usize;
    let mut wpos = 0usize;
    prepare_node(src, &mut rpos, dst, &mut wpos, dram_base, dram_size, ramdisk, trustcache, max_cpus.max(1))?;
    Some(wpos)
}

fn write_u32_dst(dst: &mut [u8], wpos: &mut usize, v: u32) -> Option<()> {
    if *wpos + 4 > dst.len() {
        return None;
    }
    dst[*wpos..*wpos + 4].copy_from_slice(&v.to_le_bytes());
    *wpos += 4;
    Some(())
}

fn write_prop_u64(dst: &mut [u8], wpos: &mut usize, name: &str, val: u64) -> Option<()> {
    if *wpos + 44 > dst.len() {
        return None;
    }
    dst[*wpos..*wpos + 32].fill(0);
    let nlen = name.len().min(31);
    dst[*wpos..*wpos + nlen].copy_from_slice(&name.as_bytes()[..nlen]);
    *wpos += 32;
    write_u32_dst(dst, wpos, 8)?;
    dst[*wpos..*wpos + 8].copy_from_slice(&val.to_le_bytes());
    *wpos += 8;
    Some(())
}

fn prepare_node(
    src: &[u8],
    rpos: &mut usize,
    dst: &mut [u8],
    wpos: &mut usize,
    dram_base: u64,
    dram_size: u64,
    ramdisk: Option<(u64, u64)>,
    trustcache: Option<(u64, u64)>,
    max_cpus: u32,
) -> Option<()> {
    let node_start = *rpos;
    let n_props = read_u32(src, rpos)?;
    let n_children = read_u32(src, rpos)?;

    let header_wpos = *wpos;
    write_u32_dst(dst, wpos, n_props)?;
    write_u32_dst(dst, wpos, n_children)?;

    let mut is_chosen = is_named_node(src, node_start, "chosen");
    let mut is_cpus = false;
    let mut is_pcie = false;
    let mut has_dram_base = false;
    let mut has_dram_size = false;
    let mut has_nvram_proxy = false;
    let mut pcie_reg_wpos: Option<usize> = None;
    let mut pcie_bus_range_wpos: Option<usize> = None;
    let mut pcie_ranges_wpos: Option<usize> = None;

    for _ in 0..n_props {
        if *rpos + 36 > src.len() {
            return None;
        }
        let name_bytes = &src[*rpos..*rpos + 32];
        let name = cstr_prefix(name_bytes);
        *rpos += 32;
        let raw_size = read_u32(src, rpos)?;
        let size = (raw_size & 0x7FFF_FFFF) as usize;
        let aligned = (size + 3) & !3;
        if *rpos + aligned > src.len() || *wpos + 36 + aligned > dst.len() {
            return None;
        }
        let val = &src[*rpos..*rpos + aligned];
        *rpos += aligned;

        if name == "name" && cstr_prefix(&val[..size]) == "chosen" {
            is_chosen = true;
        } else if name == "name" && cstr_prefix(&val[..size]) == "cpus" {
            is_cpus = true;
        } else if (name == "name" && cstr_prefix(&val[..size]) == "pcie")
            || (name == "compatible" && cstr_prefix(&val[..size]) == "pcie,vmapple1")
        {
            is_pcie = true;
        } else if name == "dram-base" {
            has_dram_base = true;
        } else if name == "dram-size" {
            has_dram_size = true;
        } else if name == "nvram-proxy-data" {
            has_nvram_proxy = true;
        }

        dst[*wpos..*wpos + 32].copy_from_slice(name_bytes);
        if name == "MemoryMapReserved-0" && size == 16 {
            if let Some((rd_addr, rd_size)) = ramdisk {
                dst[*wpos..*wpos + 32].fill(0);
                dst[*wpos..*wpos + 7].copy_from_slice(b"RAMDisk");
                *wpos += 32;
                write_u32_dst(dst, wpos, 16)?;
                dst[*wpos..*wpos + 8].copy_from_slice(&rd_addr.to_le_bytes());
                dst[*wpos + 8..*wpos + 16].copy_from_slice(&rd_size.to_le_bytes());
                *wpos += 16;
                continue;
            }
        } else if name == "MemoryMapReserved-1" && size == 16 {
            if let Some((tc_addr, tc_size)) = trustcache {
                dst[*wpos..*wpos + 32].fill(0);
                dst[*wpos..*wpos + 10].copy_from_slice(b"TrustCache");
                *wpos += 32;
                write_u32_dst(dst, wpos, 16)?;
                dst[*wpos..*wpos + 8].copy_from_slice(&tc_addr.to_le_bytes());
                dst[*wpos + 8..*wpos + 16].copy_from_slice(&tc_size.to_le_bytes());
                *wpos += 16;
                continue;
            }
        }
        *wpos += 32;
        write_u32_dst(dst, wpos, size as u32)?;
        if is_chosen && name == "random-seed" && size > 0 {
            // Fill iBoot's zeroed `chosen/random-seed` placeholder with non-zero seed bytes
            let mut seed = dram_base ^ 0x9E37_79B9_7F4A_7C15;
            for i in 0..size {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                dst[*wpos + i] = ((seed >> 33) as u8) | 1;
            }
            for i in size..aligned {
                dst[*wpos + i] = 0;
            }
        } else if is_chosen && name == "apfs-preboot-uuid" && size >= 37 {
            // Populate iBoot's zeroed `chosen/apfs-preboot-uuid` with APFS BaseSystem volume UUID
            let buuid = b"9F3096A1-7A20-4DFA-9FEB-B4FD6BF198E6\0";
            dst[*wpos..*wpos + aligned].fill(0);
            dst[*wpos..*wpos + buuid.len()].copy_from_slice(buuid);
        } else if is_chosen && name == "osenvironment" && size >= 11 {
            // Populate iBoot's `chosen/osenvironment` so macOS 15.5 knows it is in RecoveryOS
            let env = b"recoveryos\0";
            dst[*wpos..*wpos + aligned].fill(0);
            dst[*wpos..*wpos + env.len()].copy_from_slice(env);
        } else if is_chosen && name == "sepfw-load-at-boot" && size == 4 {
            // `recovery-environment/no-sepfw-load-at-boot`: tell ACM/SEPBooter SEP is not loaded
            dst[*wpos..*wpos + 4].copy_from_slice(&0u32.to_le_bytes());
        } else if is_chosen && name == "use-recovery-securityd" && size == 4 {
            // `recovery-environment/use-recovery-securityd`: use RecoveryOS securityd mode
            dst[*wpos..*wpos + 4].copy_from_slice(&1u32.to_le_bytes());
        } else if name == "nvram-bank-size" && size == 4 && val[..4] == [0, 0, 0, 0] {
            // Populate iBoot's zeroed NVRAM bank size (8 KiB) so IONVRAM.cpp initializes cleanly
            dst[*wpos..*wpos + 4].copy_from_slice(&0x2000u32.to_le_bytes());
        } else if name == "nvram-bank-count" && size == 4 && val[..4] == [0, 0, 0, 0] {
            dst[*wpos..*wpos + 4].copy_from_slice(&1u32.to_le_bytes());
        } else if name == "max-env-var-data-size" && size == 4 && val[..4] == [0, 0, 0, 0] {
            dst[*wpos..*wpos + 4].copy_from_slice(&0x1000u32.to_le_bytes());
        } else if name == "max-env-var-name-size" && size == 4 && val[..4] == [0, 0, 0, 0] {
            dst[*wpos..*wpos + 4].copy_from_slice(&0x100u32.to_le_bytes());
        } else {
            dst[*wpos..*wpos + aligned].copy_from_slice(val);
            if name == "reg" && size == 16 {
                pcie_reg_wpos = Some(*wpos);
            } else if name == "bus-range" && size == 8 {
                pcie_bus_range_wpos = Some(*wpos);
            } else if name == "ranges" && size == 28 {
                pcie_ranges_wpos = Some(*wpos);
            }
        }
        *wpos += aligned;
    }

    if is_pcie {
        // Clamp `pcie,vmapple1` ECAM `reg` size from 256 MiB (0x4000_0000..0x5000_0000) to
        // 1 MiB (Bus 0 only: 0x4000_0000..0x4010_0000) so `ml_io_map` never overlaps guest RAM
        // (phys_base >= 0x4100_0000) and never leaves stale wired PTEs in `pv_head_table`.
        if let Some(off) = pcie_reg_wpos {
            let reg_size = u64::from_le_bytes(dst[off + 8..off + 16].try_into().ok()?);
            if reg_size > 0x0010_0000 {
                dst[off + 8..off + 16].copy_from_slice(&0x0010_0000u64.to_le_bytes());
            }
        }
        if let Some(off) = pcie_bus_range_wpos {
            dst[off + 4..off + 8].copy_from_slice(&0u32.to_le_bytes());
        }
        // Relocate PCIe 32-bit MMIO window (`ranges`) from 0x5000_0000..0x7FFF_0000 (which
        // overlaps guest RAM 0x4100_0000..0x7200_0000) to 0x7800_0000..0x7A00_0000 (32 MiB
        // above guest RAM and below CodeCache/GOP).
        // ADT `ranges` layout (7 u32s): [flags=0x02000000, pci_lo, pci_hi, cpu_lo, cpu_hi, sz_lo, sz_hi]
        // where cpu_lo is relative to `arm-io` base (0x1000_0000), so 0x6800_0000 -> phys 0x7800_0000.
        if let Some(off) = pcie_ranges_wpos {
            dst[off + 4..off + 8].copy_from_slice(&0x7800_0000u32.to_le_bytes());
            dst[off + 8..off + 12].copy_from_slice(&0u32.to_le_bytes());
            dst[off + 12..off + 16].copy_from_slice(&0x6800_0000u32.to_le_bytes());
            dst[off + 16..off + 20].copy_from_slice(&0u32.to_le_bytes());
            dst[off + 20..off + 24].copy_from_slice(&0x0200_0000u32.to_le_bytes());
            dst[off + 24..off + 28].copy_from_slice(&0u32.to_le_bytes());
        }
    }

    if is_chosen {
        let mut added = 0u32;
        if !has_dram_base {
            write_prop_u64(dst, wpos, "dram-base", dram_base)?;
            added += 1;
        }
        if !has_dram_size {
            write_prop_u64(dst, wpos, "dram-size", dram_size)?;
            added += 1;
        }
        if !has_nvram_proxy {
            // Inject a valid 8 KiB CHRP NVRAM bank matching `nvram-bank-size = 0x2000`
            // with `40A0DDD2-77F8-4392-B4A3-1E7304206516:recovery-boot-mode=unused` in the
            // `system` partition so `recoveryosd` launches Language Chooser -> Recovery Springboard
            // instead of stalling on the missing Boot Picker.
            let nvram_len = 0x2000usize;
            if *wpos + 36 + nvram_len <= dst.len() {
                dst[*wpos..*wpos + 32].fill(0);
                let nm = b"nvram-proxy-data";
                dst[*wpos..*wpos + nm.len()].copy_from_slice(nm);
                *wpos += 32;
                write_u32_dst(dst, wpos, nvram_len as u32)?;
                build_recovery_nvram_bank(&mut dst[*wpos..*wpos + nvram_len]);
                *wpos += nvram_len;
                added += 1;
            }
        }
        // Inject `/chosen/boot-uuid` (APFS BaseSystem volume UUID) for XNU & `prebootensurer`
        {
            let buuid = b"9F3096A1-7A20-4DFA-9FEB-B4FD6BF198E6\0";
            let aligned_len = (buuid.len() + 3) & !3;
            if *wpos + 36 + aligned_len <= dst.len() {
                dst[*wpos..*wpos + 32].fill(0);
                dst[*wpos..*wpos + 9].copy_from_slice(b"boot-uuid");
                *wpos += 32;
                write_u32_dst(dst, wpos, buuid.len() as u32)?;
                dst[*wpos..*wpos + aligned_len].fill(0);
                dst[*wpos..*wpos + buuid.len()].copy_from_slice(buuid);
                *wpos += aligned_len;
                added += 1;
            }
        }
        if added > 0 {
            let new_nprops = n_props + added;
            dst[header_wpos..header_wpos + 4].copy_from_slice(&new_nprops.to_le_bytes());
        }
    }

    if is_cpus && n_children > max_cpus {
        dst[header_wpos + 4..header_wpos + 8].copy_from_slice(&max_cpus.to_le_bytes());
        for _ in 0..max_cpus {
            prepare_node(src, rpos, dst, wpos, dram_base, dram_size, ramdisk, trustcache, max_cpus)?;
        }
        for _ in max_cpus..n_children {
            skip_node(src, rpos)?;
        }
    } else {
        let mut kept_children = 0u32;
        for _ in 0..n_children {
            if is_unpopulated_vram_node(src, *rpos) {
                skip_node(src, rpos)?;
            } else {
                prepare_node(src, rpos, dst, wpos, dram_base, dram_size, ramdisk, trustcache, max_cpus)?;
                kept_children += 1;
            }
        }
        if kept_children != n_children {
            dst[header_wpos + 4..header_wpos + 8].copy_from_slice(&kept_children.to_le_bytes());
        }
    }
    Some(())
}

/// Compute the CHRP 16-byte partition header checksum (sum of byte 0 and bytes 2..16 with carry fold).
fn chrp_header_checksum(hdr: &[u8; 16]) -> u8 {
    let mut sum: u32 = hdr[0] as u32;
    for &b in &hdr[2..16] {
        sum += b as u32;
    }
    while sum > 0xFF {
        sum = (sum & 0xFF) + (sum >> 8);
    }
    sum as u8
}

/// Standard Adler-32 checksum used by XNU `IONVRAMCHRPHandler`.
fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

/// Populate an 8 KiB CHRP NVRAM bank (`apple_nvram_header` + `system` + `common` partitions)
/// with `recovery-boot-mode=unused` in the Apple System NVRAM (`40A0DDD2-...`) partition.
fn build_recovery_nvram_bank(buf: &mut [u8]) {
    buf.fill(0);
    if buf.len() < 0x2000 {
        return;
    }

    // Partition 1: `system` (offset 0x20..0x1000, 254 x 16-byte blocks = 4064 bytes)
    {
        let mut hdr = [0u8; 16];
        hdr[0] = 0x70; // NVRAM_CHRP_SIG_SYSTEM
        hdr[2..4].copy_from_slice(&254u16.to_le_bytes());
        hdr[4..10].copy_from_slice(b"system");
        hdr[1] = chrp_header_checksum(&hdr);
        buf[0x20..0x30].copy_from_slice(&hdr);

        let entry = b"recovery-boot-mode=unused\0";
        buf[0x30..0x30 + entry.len()].copy_from_slice(entry);
    }

    // Partition 2: `common` (offset 0x1000..0x2000, 256 x 16-byte blocks = 4096 bytes)
    {
        let mut hdr = [0u8; 16];
        hdr[0] = 0x70; // NVRAM_CHRP_SIG_SYSTEM
        hdr[2..4].copy_from_slice(&256u16.to_le_bytes());
        hdr[4..10].copy_from_slice(b"common");
        hdr[1] = chrp_header_checksum(&hdr);
        buf[0x1000..0x1010].copy_from_slice(&hdr);
    }

    // Outer `apple_nvram_header` (offset 0x00..0x20)
    {
        let mut hdr = [0u8; 16];
        hdr[0] = 0x5A; // NVRAM_CHRP_SIG_APPLE
        hdr[2..4].copy_from_slice(&2u16.to_le_bytes()); // 2 x 16 = 32 bytes
        hdr[4..9].copy_from_slice(b"nvram");
        hdr[1] = chrp_header_checksum(&hdr);
        buf[0x00..0x10].copy_from_slice(&hdr);
        // generation = 1 at offset 0x14..0x18 (padding 0x18..0x20 = 0)
        buf[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        // adler32 over bytes [0x14..buf.len()] stored at 0x10..0x14
        let csum = adler32(&buf[0x14..]);
        buf[0x10..0x14].copy_from_slice(&csum.to_le_bytes());
    }
}

/// Pre-scan a node's property list to check if its `name` property equals `target`,
/// so `chosen` overrides work regardless of property ordering in the ADT.
fn is_named_node(src: &[u8], start_pos: usize, target: &str) -> bool {
    let mut pos = start_pos;
    let Some(n_props) = read_u32(src, &mut pos) else {
        return false;
    };
    let Some(_) = read_u32(src, &mut pos) else {
        return false;
    };
    for _ in 0..n_props {
        if pos + 36 > src.len() {
            return false;
        }
        let name = cstr_prefix(&src[pos..pos + 32]);
        pos += 32;
        let Some(raw_size) = read_u32(src, &mut pos) else {
            return false;
        };
        let size = (raw_size & 0x7FFF_FFFF) as usize;
        let aligned = (size + 3) & !3;
        if pos + aligned > src.len() {
            return false;
        }
        if name == "name" && cstr_prefix(&src[pos..pos + size]) == target {
            return true;
        }
        pos += aligned;
    }
    false
}

/// Detect iBoot's unpopulated `/vram` template node (`name == "vram"` and zeroed `reg`).
/// On `vma2`, leaving a zero-sized `/vram` node causes `IOSurfaceRoot::start` to expect 1
/// device memory region while `IOSurfaceDeviceMemoryRegion::init` fails, permanently
/// deadlocking `IOSurfaceRoot::lookupMemoryRegion` (and thus `WindowServer`).
fn is_unpopulated_vram_node(src: &[u8], start_pos: usize) -> bool {
    let mut pos = start_pos;
    let Some(n_props) = read_u32(src, &mut pos) else {
        return false;
    };
    let Some(_) = read_u32(src, &mut pos) else {
        return false;
    };
    let mut is_vram = false;
    let mut zero_reg = false;
    for _ in 0..n_props {
        if pos + 36 > src.len() {
            return false;
        }
        let name = cstr_prefix(&src[pos..pos + 32]);
        pos += 32;
        let Some(raw_size) = read_u32(src, &mut pos) else {
            return false;
        };
        let size = (raw_size & 0x7FFF_FFFF) as usize;
        let aligned = (size + 3) & !3;
        if pos + aligned > src.len() {
            return false;
        }
        let val = &src[pos..pos + size];
        if name == "name" && cstr_prefix(val) == "vram" {
            is_vram = true;
        } else if name == "reg" && size >= 16 && val[..16].iter().all(|&b| b == 0) {
            zero_reg = true;
        }
        pos += aligned;
    }
    is_vram && zero_reg
}

fn skip_node(src: &[u8], rpos: &mut usize) -> Option<()> {
    let n_props = read_u32(src, rpos)?;
    let n_children = read_u32(src, rpos)?;
    for _ in 0..n_props {
        if *rpos + 36 > src.len() {
            return None;
        }
        *rpos += 32;
        let raw_size = read_u32(src, rpos)?;
        let size = (raw_size & 0x7FFF_FFFF) as usize;
        let aligned = (size + 3) & !3;
        if *rpos + aligned > src.len() {
            return None;
        }
        *rpos += aligned;
    }
    for _ in 0..n_children {
        skip_node(src, rpos)?;
    }
    Some(())
}

/// Sanitize an Apple DeviceTree template (`DeviceTree.*.im4p`) in-place by clearing
/// bit 31 (the iBoot template/placeholder flag) on every property size field so XNU's
/// `SecureDTInit()` does not advance 2GB past the end of the DeviceTree.
pub fn sanitize_adt_in_place(data: &mut [u8]) -> Option<usize> {
    let mut pos = 0usize;
    let mut cleared = 0usize;
    sanitize_node(data, &mut pos, &mut cleared)?;
    Some(cleared)
}

fn sanitize_node(data: &mut [u8], pos: &mut usize, cleared: &mut usize) -> Option<()> {
    let n_props = read_u32(data, pos)?;
    let n_children = read_u32(data, pos)?;
    for _ in 0..n_props {
        if *pos + 36 > data.len() {
            return None;
        }
        *pos += 32; // name
        let size_off = *pos;
        let raw_size = read_u32(data, pos)?;
        let size = (raw_size & 0x7FFF_FFFF) as usize;
        if (raw_size & 0x8000_0000) != 0 {
            data[size_off..size_off + 4].copy_from_slice(&(size as u32).to_le_bytes());
            *cleared += 1;
        }
        let aligned = (size + 3) & !3;
        if *pos + aligned > data.len() {
            return None;
        }
        *pos += aligned;
    }
    for _ in 0..n_children {
        sanitize_node(data, pos, cleared)?;
    }
    Some(())
}

/// Walk a binary Apple DeviceTree and discover total node count and the first
/// UART (`uart0` / `serial0` / `arm,pl011`) physical `reg` base address.
pub fn inspect_adt(data: &[u8]) -> Option<AdtSummary> {
    let mut pos = 0usize;
    let mut summary = AdtSummary {
        node_count: 0,
        uart_phys_base: None,
    };
    walk_node(data, &mut pos, &mut summary, 0)?;
    Some(summary)
}

fn read_u32(data: &[u8], pos: &mut usize) -> Option<u32> {
    if *pos + 4 > data.len() {
        return None;
    }
    let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().ok()?);
    *pos += 4;
    Some(v)
}

fn cstr_prefix<'a>(bytes: &'a [u8]) -> &'a str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    core::str::from_utf8(&bytes[..end]).unwrap_or("")
}

fn walk_node(data: &[u8], pos: &mut usize, summary: &mut AdtSummary, bus_base: u64) -> Option<()> {
    let n_props = read_u32(data, pos)?;
    let n_children = read_u32(data, pos)?;
    summary.node_count += 1;

    let mut is_uart = false;
    let mut node_reg: Option<u64> = None;
    let mut child_bus_base = bus_base;

    for _ in 0..n_props {
        if *pos + 36 > data.len() {
            return None;
        }
        let name = cstr_prefix(&data[*pos..*pos + 32]);
        *pos += 32;
        let raw_size = read_u32(data, pos)?;
        // Bit 31 in Apple ADT property size is a template/placeholder flag; mask it off
        let size = (raw_size & 0x7FFF_FFFF) as usize;
        let aligned = (size + 3) & !3;
        if *pos + aligned > data.len() {
            return None;
        }
        let val = &data[*pos..*pos + size];
        *pos += aligned;

        if name == "name" {
            let n = cstr_prefix(val);
            if n == "uart0" || n == "serial0" || n.starts_with("uart") {
                is_uart = true;
            }
        } else if name == "compatible" {
            let c = cstr_prefix(val);
            if c.contains("pl011") || c.contains("uart") {
                is_uart = true;
            }
        } else if name == "reg" && val.len() >= 8 {
            node_reg = Some(u64::from_le_bytes(val[0..8].try_into().ok()?));
        } else if name == "ranges" && val.len() >= 16 {
            // Apple ADT `ranges`: (child_addr: u64, parent_addr: u64, size: u64)
            let parent_addr = u64::from_le_bytes(val[8..16].try_into().ok()?);
            child_bus_base = bus_base.wrapping_add(parent_addr);
        }
    }

    if is_uart && summary.uart_phys_base.is_none() {
        if let Some(reg) = node_reg {
            summary.uart_phys_base = Some(bus_base.wrapping_add(reg));
        }
    }

    for _ in 0..n_children {
        walk_node(data, pos, summary, child_bus_base)?;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AdtBuilder;

    #[test]
    fn reads_synthetic_vma2_adt_and_finds_uart_reg() {
        let mut buf = [0u8; 2048];
        let mut b = AdtBuilder::new(&mut buf);
        b.begin_node(1, 1).unwrap();
        b.prop_str("name", "device-tree").unwrap();
        b.begin_node(3, 0).unwrap();
        b.prop_str("name", "uart0").unwrap();
        b.prop_str("compatible", "arm,pl011").unwrap();
        b.prop_u64("reg", 0x0900_0000).unwrap();
        let len = b.len();

        let summary = inspect_adt(&buf[..len]).unwrap();
        assert_eq!(summary.node_count, 2);
        assert_eq!(summary.uart_phys_base, Some(0x0900_0000));
    }

    #[test]
    fn prepares_recovery_chosen_and_chrp_nvram_bank() {
        let mut src = [0u8; 4096];
        let mut b = AdtBuilder::new(&mut src);
        b.begin_node(1, 1).unwrap();
        b.prop_str("name", "device-tree").unwrap();
        b.begin_node(4, 0).unwrap();
        b.prop_u32("sepfw-load-at-boot", 1).unwrap();
        b.prop_u32("use-recovery-securityd", 0).unwrap();
        b.prop_bytes("osenvironment", &[0u8; 32]).unwrap();
        b.prop_str("name", "chosen").unwrap();
        let src_len = b.len();

        let mut dst = [0u8; 16384];
        let out_len = prepare_adt_for_boot(&src[..src_len], &mut dst, 0x8_0000_0000, 0x1_0000_0000).unwrap();
        assert!(out_len > 0x2000);

        // Verify CHRP NVRAM bank checksums & recovery-boot-mode=unused
        let mut bank = [0u8; 0x2000];
        build_recovery_nvram_bank(&mut bank);
        assert_eq!(bank[0], 0x5A);
        assert_eq!(bank[1], chrp_header_checksum(bank[0..16].try_into().unwrap()));
        let stored_adler = u32::from_le_bytes(bank[0x10..0x14].try_into().unwrap());
        assert_eq!(stored_adler, adler32(&bank[0x14..]));
        assert_eq!(bank[0x20], 0x70);
        assert_eq!(&bank[0x24..0x2A], b"system");
        assert!(bank[0x30..0x50].starts_with(b"recovery-boot-mode=unused\0"));
        assert_eq!(bank[0x1000], 0x70);
        assert_eq!(&bank[0x1004..0x100A], b"common");
    }
}
