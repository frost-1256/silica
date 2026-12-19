//! Clean-room `#![no_std]` ARM64 ACPI 6.3 table generator for Windows on ARM (WoA).
//!
//! Builds a valid ACPI 6.3 table set in guest physical memory:
//! - `RSDP` v2 -> `XSDT`
//! - `FADT` (HW-reduced ACPI + `PSCI_COMPLIANT | PSCI_USE_HVC`)
//! - `MADT` (GICv3: `GICC` + `GICD` + `GICR`)
//! - `GTDT` (ARM Generic Timer: EL1 Secure/Non-Secure/Virtual/Hypervisor PPIs)
//! - `MCFG` (PCIe ECAM at `0x4000_0000`)
//! - `SPCR` (ARM PL011 UART at `0x0900_0000`, INTID 33)
//! - `DSDT` (minimal AML defining `\_SB.CPU0`)

#[derive(Debug, Clone, Copy)]
pub struct AcpiConfig {
    pub base_phys: u64,
    pub gicd_base: u64,
    pub gicr_base: u64,
    pub gicr_size: u32,
    pub uart_base: u64,
    pub uart_intid: u32,
    pub pcie_ecam_base: u64,
}

impl AcpiConfig {
    pub const fn silica_default(base_phys: u64) -> Self {
        Self {
            base_phys,
            gicd_base: 0x1000_0000,
            gicr_base: 0x1002_0000,
            gicr_size: 0x0004_0000,
            uart_base: 0x0900_0000,
            uart_intid: 33,
            pcie_ecam_base: 0x4000_0000,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AcpiBuildResult {
    pub rsdp_phys: u64,
    pub total_bytes: usize,
}

fn acpi_checksum(bytes: &[u8]) -> u8 {
    let mut sum = 0u8;
    for &b in bytes {
        sum = sum.wrapping_add(b);
    }
    0u8.wrapping_sub(sum)
}

fn write_sdt_header(buf: &mut [u8], sig: &[u8; 4], len: u32, rev: u8) {
    buf[0..4].copy_from_slice(sig);
    buf[4..8].copy_from_slice(&len.to_le_bytes());
    buf[8] = rev;
    buf[9] = 0; // checksum filled later
    buf[10..16].copy_from_slice(b"SILICA");
    buf[16..24].copy_from_slice(b"ARM64WOA");
    buf[24..28].copy_from_slice(&1u32.to_le_bytes()); // OEM revision
    buf[28..32].copy_from_slice(b"SLIC");
    buf[32..36].copy_from_slice(&1u32.to_le_bytes());
}

fn finalize_sdt(buf: &mut [u8], len: usize) {
    buf[9] = 0;
    buf[9] = acpi_checksum(&buf[..len]);
}

/// Build ARM64 ACPI 6.3 tables into `dst` (which must live at guest physical address `cfg.base_phys`).
/// `dst` must be at least 4096 bytes.
pub fn build_arm64_acpi(cfg: &AcpiConfig, dst: &mut [u8]) -> Option<AcpiBuildResult> {
    if dst.len() < 4096 {
        return None;
    }
    for b in dst[..4096].iter_mut() {
        *b = 0;
    }

    let mut off = 0usize;
    let align16 = |x: usize| (x + 15) & !15;

    // 1. Reserve RSDP v2 (36 bytes) at offset 0
    let rsdp_off = off;
    let rsdp_phys = cfg.base_phys + rsdp_off as u64;
    off = align16(off + 36);

    // 2. DSDT (minimal valid AML: Scope(\_SB) { Device(CPU0) { Name(_HID, "ACPI0007") Name(_UID, 0) } })
    let dsdt_off = off;
    let dsdt_phys = cfg.base_phys + dsdt_off as u64;
    // Hand-assembled minimal AML body:
    // Scope(\_SB_) { Device(CPU0) { Name(_HID, "ACPI0007") Name(_UID, Zero) } }
    let aml: &[u8] = &[
        0x10, 0x26, // ScopeOp, PkgLength = 38 bytes (including PkgLength byte)
        b'\\', b'_', b'S', b'B', b'_',
        0x5B, 0x82, 0x1E, // DeviceOp, PkgLength = 30
        b'C', b'P', b'U', b'0',
        0x08, b'_', b'H', b'I', b'D', 0x0D, // Name(_HID, String)
        b'A', b'C', b'P', b'I', b'0', b'0', b'0', b'7', 0x00,
        0x08, b'_', b'U', b'I', b'D', 0x00, // Name(_UID, Zero)
    ];
    let dsdt_len = 36 + aml.len();
    write_sdt_header(&mut dst[dsdt_off..], b"DSDT", dsdt_len as u32, 2);
    dst[dsdt_off + 36..dsdt_off + dsdt_len].copy_from_slice(aml);
    finalize_sdt(&mut dst[dsdt_off..], dsdt_len);
    off = align16(off + dsdt_len);

    // 3. FADT (ACPI 6.3, 276 bytes, HW_REDUCED_ACPI | PSCI_COMPLIANT | PSCI_USE_HVC)
    let fadt_off = off;
    let fadt_phys = cfg.base_phys + fadt_off as u64;
    let fadt_len = 276usize;
    write_sdt_header(&mut dst[fadt_off..], b"FACP", fadt_len as u32, 6);
    // Flags at offset 112: bit 20 = HW_REDUCED_ACPI (0x0010_0000), bit 21 = LOW_POWER_S0_IDLE_CAPABLE
    dst[fadt_off + 112..fadt_off + 116].copy_from_slice(&0x0010_0000u32.to_le_bytes());
    // ARM_BOOT_ARCH at offset 129 (2 bytes): bit 0 = PSCI_COMPLIANT, bit 1 = PSCI_USE_HVC
    dst[fadt_off + 129..fadt_off + 131].copy_from_slice(&0x0003u16.to_le_bytes());
    // FADT Minor Version at offset 131: 3 (ACPI 6.3)
    dst[fadt_off + 131] = 3;
    // X_DSDT at offset 140
    dst[fadt_off + 140..fadt_off + 148].copy_from_slice(&dsdt_phys.to_le_bytes());
    // Hypervisor Vendor Identity at offset 268
    dst[fadt_off + 268..fadt_off + 276].copy_from_slice(b"SILICA  ");
    finalize_sdt(&mut dst[fadt_off..], fadt_len);
    off = align16(off + fadt_len);

    // 4. MADT (APIC): header(44) + GICD(24) + GICC(80) + GICR(16) = 164 bytes
    let madt_off = off;
    let madt_phys = cfg.base_phys + madt_off as u64;
    let madt_len = 44 + 24 + 80 + 16;
    write_sdt_header(&mut dst[madt_off..], b"APIC", madt_len as u32, 5);
    // Local Interrupt Controller Address (36..40) = 0, Flags (40..44) = 0
    // GICD (Type 12, Length 24) at +44
    let gicd = madt_off + 44;
    dst[gicd] = 12;
    dst[gicd + 1] = 24;
    dst[gicd + 8..gicd + 16].copy_from_slice(&cfg.gicd_base.to_le_bytes());
    dst[gicd + 20] = 3; // GIC Version = 3
    // GICC (Type 11, Length 80) at +68 (ACPI 6.3 Table 5-46)
    let gicc = gicd + 24;
    dst[gicc] = 11;
    dst[gicc + 1] = 80;
    // CPU Interface Number (4..8) = 0, ACPI Processor UID (8..12) = 0
    dst[gicc + 12..gicc + 16].copy_from_slice(&1u32.to_le_bytes()); // Flags: Enabled
    // Parking Protocol Version (16..20) = 0
    dst[gicc + 20..gicc + 24].copy_from_slice(&23u32.to_le_bytes()); // Performance Interrupt GSIV = PPI 23
    // Parked Address (24..32) = 0, Physical Base Address (32..40) = 0, GICV (40..48) = 0, GICH (48..56) = 0
    dst[gicc + 56..gicc + 60].copy_from_slice(&25u32.to_le_bytes()); // VGIC Maintenance Interrupt = PPI 25
    // GICR Base Address (60..68) = 0 (Redistributor is described by Type 14 GICR discovery range)
    // MPIDR (68..76) = 0, Efficiency Class (76) = 0, Reserved (77) = 0, SPE (78..80) = 0
    // GICR (Type 14, Length 16) at +148
    let gicr = gicc + 80;
    dst[gicr] = 14;
    dst[gicr + 1] = 16;
    dst[gicr + 4..gicr + 12].copy_from_slice(&cfg.gicr_base.to_le_bytes());
    dst[gicr + 12..gicr + 16].copy_from_slice(&cfg.gicr_size.to_le_bytes());
    finalize_sdt(&mut dst[madt_off..], madt_len);
    off = align16(off + madt_len);

    // 5. GTDT (Generic Timer Description Table, Rev 3, 104 bytes)
    let gtdt_off = off;
    let gtdt_phys = cfg.base_phys + gtdt_off as u64;
    let gtdt_len = 104usize;
    write_sdt_header(&mut dst[gtdt_off..], b"GTDT", gtdt_len as u32, 3);
    dst[gtdt_off + 36..gtdt_off + 44].copy_from_slice(&u64::MAX.to_le_bytes()); // CntControlBase = invalid
    // Secure EL1 GSIV (48..52) = 29, Flags (52..56) = 0x2 (Active Low Level)
    dst[gtdt_off + 48..gtdt_off + 52].copy_from_slice(&29u32.to_le_bytes());
    dst[gtdt_off + 52..gtdt_off + 56].copy_from_slice(&2u32.to_le_bytes());
    // Non-Secure EL1 GSIV (56..60) = 30, Flags (60..64) = 0x2
    dst[gtdt_off + 56..gtdt_off + 60].copy_from_slice(&30u32.to_le_bytes());
    dst[gtdt_off + 60..gtdt_off + 64].copy_from_slice(&2u32.to_le_bytes());
    // Virtual Timer GSIV (64..68) = 27, Flags (68..72) = 0x2
    dst[gtdt_off + 64..gtdt_off + 68].copy_from_slice(&27u32.to_le_bytes());
    dst[gtdt_off + 68..gtdt_off + 72].copy_from_slice(&2u32.to_le_bytes());
    // Non-Secure EL2 GSIV (72..76) = 26, Flags (76..80) = 0x2
    dst[gtdt_off + 72..gtdt_off + 76].copy_from_slice(&26u32.to_le_bytes());
    dst[gtdt_off + 76..gtdt_off + 80].copy_from_slice(&2u32.to_le_bytes());
    dst[gtdt_off + 80..gtdt_off + 88].copy_from_slice(&u64::MAX.to_le_bytes()); // CntReadBase = invalid
    finalize_sdt(&mut dst[gtdt_off..], gtdt_len);
    off = align16(off + gtdt_len);

    // 6. MCFG (PCIe ECAM, 60 bytes)
    let mcfg_off = off;
    let mcfg_phys = cfg.base_phys + mcfg_off as u64;
    let mcfg_len = 60usize;
    write_sdt_header(&mut dst[mcfg_off..], b"MCFG", mcfg_len as u32, 1);
    dst[mcfg_off + 44..mcfg_off + 52].copy_from_slice(&cfg.pcie_ecam_base.to_le_bytes());
    dst[mcfg_off + 52..mcfg_off + 54].copy_from_slice(&0u16.to_le_bytes()); // Segment 0
    dst[mcfg_off + 54] = 0; // Start bus
    dst[mcfg_off + 55] = 0; // End bus
    finalize_sdt(&mut dst[mcfg_off..], mcfg_len);
    off = align16(off + mcfg_len);

    // 7. SPCR (Serial Port Console Redirection -> PL011 UART, Rev 2, 80 bytes)
    let spcr_off = off;
    let spcr_phys = cfg.base_phys + spcr_off as u64;
    let spcr_len = 80usize;
    write_sdt_header(&mut dst[spcr_off..], b"SPCR", spcr_len as u32, 2);
    dst[spcr_off + 36] = 0x03; // Interface Type: ARM PL011 UART
    // Base Address GAS (offset 40, 12 bytes): SystemMemory(0), bit_width=32, access_size=3(dword)
    dst[spcr_off + 40] = 0;
    dst[spcr_off + 41] = 32;
    dst[spcr_off + 42] = 0;
    dst[spcr_off + 43] = 3;
    dst[spcr_off + 44..spcr_off + 52].copy_from_slice(&cfg.uart_base.to_le_bytes());
    dst[spcr_off + 52] = 0x08; // Interrupt Type: ARM GIC
    dst[spcr_off + 54..spcr_off + 58].copy_from_slice(&cfg.uart_intid.to_le_bytes());
    dst[spcr_off + 58] = 7; // Baud Rate: 115200
    dst[spcr_off + 59] = 0; // Parity: none
    dst[spcr_off + 60] = 1; // Stop bits: 1
    dst[spcr_off + 64] = 0xFF; // PCI device/vendor not PCI
    dst[spcr_off + 65] = 0xFF;
    dst[spcr_off + 66] = 0xFF;
    dst[spcr_off + 67] = 0xFF;
    finalize_sdt(&mut dst[spcr_off..], spcr_len);
    off = align16(off + spcr_len);

    // 8. XSDT (header 36 + 5 * 8 = 76 bytes)
    let xsdt_off = off;
    let xsdt_phys = cfg.base_phys + xsdt_off as u64;
    let entries = [fadt_phys, madt_phys, gtdt_phys, mcfg_phys, spcr_phys];
    let xsdt_len = 36 + entries.len() * 8;
    write_sdt_header(&mut dst[xsdt_off..], b"XSDT", xsdt_len as u32, 1);
    for (i, &addr) in entries.iter().enumerate() {
        let p = xsdt_off + 36 + i * 8;
        dst[p..p + 8].copy_from_slice(&addr.to_le_bytes());
    }
    finalize_sdt(&mut dst[xsdt_off..], xsdt_len);
    off = align16(off + xsdt_len);

    // 9. Populate RSDP v2 at offset 0
    dst[rsdp_off..rsdp_off + 8].copy_from_slice(b"RSD PTR ");
    dst[rsdp_off + 9..rsdp_off + 15].copy_from_slice(b"SILICA");
    dst[rsdp_off + 15] = 2; // Revision 2 (ACPI 2.0+)
    dst[rsdp_off + 20..rsdp_off + 24].copy_from_slice(&36u32.to_le_bytes());
    dst[rsdp_off + 24..rsdp_off + 32].copy_from_slice(&xsdt_phys.to_le_bytes());
    dst[rsdp_off + 8] = acpi_checksum(&dst[rsdp_off..rsdp_off + 20]);
    dst[rsdp_off + 32] = acpi_checksum(&dst[rsdp_off..rsdp_off + 36]);

    Some(AcpiBuildResult { rsdp_phys, total_bytes: off })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_valid_arm64_acpi_tables_with_exact_checksums() {
        let mut buf = [0u8; 4096];
        let cfg = AcpiConfig::silica_default(0x1_0200_0000);
        let res = build_arm64_acpi(&cfg, &mut buf).expect("build_arm64_acpi");
        assert_eq!(res.rsdp_phys, 0x1_0200_0000);
        assert_eq!(&buf[0..8], b"RSD PTR ");
        assert_eq!(acpi_checksum(&buf[0..20]), 0);
        assert_eq!(acpi_checksum(&buf[0..36]), 0);
        let xsdt_phys = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let xsdt_off = (xsdt_phys - cfg.base_phys) as usize;
        assert_eq!(&buf[xsdt_off..xsdt_off + 4], b"XSDT");
        let xsdt_len = u32::from_le_bytes(buf[xsdt_off + 4..xsdt_off + 8].try_into().unwrap()) as usize;
        assert_eq!(acpi_checksum(&buf[xsdt_off..xsdt_off + xsdt_len]), 0);
    }
}
