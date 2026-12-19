#![no_std]

//! Hardware Shadow MMU: walks ARM64 16KB page tables (`ARM64_16K`) and lazily
//! materializes 4 contiguous x86_64 4KB PTEs per 16KB guest page in `CR3`.

pub const GUEST_PAGE_SIZE: u64 = 16 * 1024;
pub const GUEST_PAGE_SHIFT: u32 = 14;
pub const HOST_PAGE_SIZE: u64 = 4 * 1024;
pub const HOST_PAGE_SHIFT: u32 = 12;
pub const HOST_PAGES_PER_GUEST_PAGE: usize = 4;

// x86_64 PTE flags
pub const X64_PTE_PRESENT: u64 = 1 << 0;
pub const X64_PTE_WRITABLE: u64 = 1 << 1;
pub const X64_PTE_USER: u64 = 1 << 2;
pub const X64_PTE_PWT: u64 = 1 << 3;
pub const X64_PTE_PCD: u64 = 1 << 4;
pub const X64_PTE_ACCESSED: u64 = 1 << 5;
pub const X64_PTE_DIRTY: u64 = 1 << 6;
pub const X64_PTE_PS: u64 = 1 << 7;
pub const X64_PTE_GLOBAL: u64 = 1 << 8;
pub const X64_PTE_NX: u64 = 1 << 63;
pub const X64_PTE_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

/// Compute an 8-bit mask of which `MAIR_EL1` attribute indices (0..7) represent Device memory.
#[inline]
pub const fn device_attr_mask_from_mair(mair_el1: u64) -> u8 {
    let mut mask = 0u8;
    let mut i = 0;
    while i < 8 {
        let attr = ((mair_el1 >> (i * 8)) & 0xFF) as u8;
        // In ARM64 MAIR, top nibble == 0b0000 means Device-nGnRnE / nGnRE / nGRE / GRE
        if (attr & 0xF0) == 0 {
            mask |= 1 << i;
        }
        i += 1;
    }
    mask
}

/// Active ARM64 stage-1 translation granule (derived from `TCR_EL1.TG0` / `TG1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageGranule {
    Granule4K,
    Granule16K,
}

impl PageGranule {
    #[inline]
    pub const fn page_size(self) -> u64 {
        match self {
            PageGranule::Granule4K => 4 * 1024,
            PageGranule::Granule16K => 16 * 1024,
        }
    }

    #[inline]
    pub const fn page_mask(self) -> u64 {
        self.page_size() - 1
    }
}

/// Decode the active ARM64 translation granule from `TCR_EL1` for low (`TTBR0`) or high (`TTBR1`) VAs.
/// Preserves legacy 16KB default when `tcr_el1 == 0` (used by unit tests and early XNU setup).
#[inline]
pub const fn granule_from_tcr(tcr_el1: u64, is_high: bool) -> PageGranule {
    if tcr_el1 == 0 {
        return PageGranule::Granule16K;
    }
    if is_high {
        match (tcr_el1 >> 30) & 0b11 {
            0b10 => PageGranule::Granule4K,
            0b01 => PageGranule::Granule16K,
            _ => PageGranule::Granule16K,
        }
    } else {
        match (tcr_el1 >> 14) & 0b11 {
            0b00 => PageGranule::Granule4K,
            0b10 => PageGranule::Granule16K,
            _ => PageGranule::Granule16K,
        }
    }
}

/// Decoded ARM64 stage-1 leaf page descriptor (4KB or 16KB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arm64LeafPte {
    pub phys_addr: u64,
    pub writable: bool,
    pub user_accessible: bool,
    pub exec_el1: bool,
    pub exec_el0: bool,
    pub device_memory: bool,
    pub attr_index: u8,
}

impl Arm64LeafPte {
    /// Parse a raw ARM64 L3 (16KB page) descriptor (bits [1:0] == 0b11)
    /// or L2 block descriptor (bits [1:0] == 0b01, with `is_block = true`).
    pub fn from_raw(raw: u64, device_attr_mask: u8) -> Option<Self> {
        if (raw & 0b11) != 0b11 {
            return None;
        }
        Self::parse_fields(raw, raw & 0x0000_FFFF_FFFF_C000, device_attr_mask)
    }

    fn parse_fields(raw: u64, phys_addr: u64, device_attr_mask: u8) -> Option<Self> {
        let ap = ((raw >> 6) & 0b11) as u8;
        let user_accessible = (ap & 0b01) != 0;
        let writable = (ap & 0b10) == 0;
        let pxn = ((raw >> 53) & 1) != 0;
        let uxn = ((raw >> 54) & 1) != 0;
        let attr_index = ((raw >> 2) & 0b111) as u8;
        let device_memory = ((device_attr_mask >> attr_index) & 1) != 0;

        Some(Self {
            phys_addr,
            writable,
            user_accessible,
            exec_el1: !pxn,
            exec_el0: !uxn,
            device_memory,
            attr_index,
        })
    }

    /// Parse a raw ARM64 L3 (4KB page) descriptor (bits [1:0] == 0b11).
    pub fn from_raw_4k(raw: u64, device_attr_mask: u8) -> Option<Self> {
        if (raw & 0b11) != 0b11 {
            return None;
        }
        Self::parse_fields(raw, raw & 0x0000_FFFF_FFFF_F000, device_attr_mask)
    }

    /// Convert this 4KB ARM64 leaf PTE into a single x86_64 4KB PTE.
    pub fn to_x64_pte_4k(&self) -> u64 {
        let mut flags = X64_PTE_PRESENT | X64_PTE_ACCESSED;
        if self.writable {
            flags |= X64_PTE_WRITABLE | X64_PTE_DIRTY;
        }
        if self.user_accessible {
            flags |= X64_PTE_USER;
        }
        if self.device_memory {
            flags |= X64_PTE_PCD | X64_PTE_PWT;
        }
        flags |= X64_PTE_NX;
        (self.phys_addr & X64_PTE_ADDR_MASK) | flags
    }

    /// Convert this 16KB ARM64 leaf PTE into 4 contiguous x86_64 4KB PTEs.
    pub fn to_x64_ptes(&self) -> [u64; HOST_PAGES_PER_GUEST_PAGE] {
        let mut flags = X64_PTE_PRESENT | X64_PTE_ACCESSED;
        if self.writable {
            flags |= X64_PTE_WRITABLE | X64_PTE_DIRTY;
        }
        if self.user_accessible {
            flags |= X64_PTE_USER;
        }
        if self.device_memory {
            flags |= X64_PTE_PCD | X64_PTE_PWT;
        }
        // Guest ARM64 memory is never executed directly as x86_64 instructions
        flags |= X64_PTE_NX;

        let base = self.phys_addr & X64_PTE_ADDR_MASK;
        [
            (base + 0x0000) | flags,
            (base + 0x1000) | flags,
            (base + 0x2000) | flags,
            (base + 0x3000) | flags,
        ]
    }
}

/// Walk an ARM64 16KB stage-1 page table respecting `TCR_EL1` (`T0SZ` / `T1SZ`),
/// supporting 2-level (`va_bits <= 36`), 3-level (`va_bits <= 47`, e.g. XNU `T1SZ=25` 39-bit VA),
/// and 4-level (`va_bits == 48`), returning the resolved leaf or the exact ARM64 translation-fault
/// DFSC (`0x04`=L0, `0x05`=L1, `0x06`=L2, `0x07`=L3).
pub fn walk_arm64_16k_with_dfsc<F, V>(
    ttbr_val: u64,
    va: u64,
    mair_el1: u64,
    tcr_el1: u64,
    mut read_u64: F,
    mut valid_pa: V,
) -> Result<Arm64LeafPte, u8>
where
    F: FnMut(u64) -> u64,
    V: FnMut(u64) -> bool,
{
    let root_base = ttbr_val & 0x0000_FFFF_FFFF_C000;
    let is_high = (va >> 63) != 0;
    let raw_tsz = if is_high {
        ((tcr_el1 >> 16) & 0x3F) as u32
    } else {
        (tcr_el1 & 0x3F) as u32
    };
    let tsz = if raw_tsz == 0 { 17 } else { raw_tsz };
    let va_bits = 64u32.saturating_sub(tsz);
    let device_mask = device_attr_mask_from_mair(mair_el1);

    let root_dfsc = if va_bits <= 36 {
        0x06u8 // Level 2
    } else if va_bits <= 47 {
        0x05u8 // Level 1
    } else {
        0x04u8 // Level 0
    };
    if root_base == 0 || !valid_pa(root_base) {
        return Err(root_dfsc);
    }

    // Resolve down to L2 base according to `va_bits`
    let (l2_base, l2_mask) = if va_bits <= 36 {
        // 2-level (starts at L2)
        let l2_bits = va_bits.saturating_sub(25).min(11);
        (root_base, (1u64 << l2_bits) - 1)
    } else if va_bits <= 47 {
        // 3-level (starts at L1): e.g. Apple Silicon XNU T1SZ=25 -> va_bits=39 -> l1_bits=3 (8 entries)
        let l1_bits = (va_bits - 36).min(11);
        let l1_mask = (1u64 << l1_bits) - 1;
        let l1_idx = (va >> 36) & l1_mask;
        let addr = root_base + l1_idx * 8;
        if !valid_pa(addr) {
            return Err(0x05);
        }
        let l1_desc = read_u64(addr);
        if (l1_desc & 0b11) != 0b11 {
            return Err(0x05);
        }
        (l1_desc & 0x0000_FFFF_FFFF_C000, 0x7FF)
    } else {
        // 4-level (starts at L0)
        let l0_idx = (va >> 47) & 0x1;
        let addr0 = root_base + l0_idx * 8;
        if !valid_pa(addr0) {
            return Err(0x04);
        }
        let l0_desc = read_u64(addr0);
        if (l0_desc & 0b11) != 0b11 {
            return Err(0x04);
        }
        let l1_base = l0_desc & 0x0000_FFFF_FFFF_C000;
        let l1_idx = (va >> 36) & 0x7FF;
        let addr1 = l1_base + l1_idx * 8;
        if l1_base == 0 || !valid_pa(addr1) {
            return Err(0x05);
        }
        let l1_desc = read_u64(addr1);
        if (l1_desc & 0b11) != 0b11 {
            return Err(0x05);
        }
        (l1_desc & 0x0000_FFFF_FFFF_C000, 0x7FF)
    };

    let l2_idx = (va >> 25) & l2_mask;
    let l3_idx = (va >> 14) & 0x7FF;
    let l2_addr = l2_base + l2_idx * 8;
    if l2_base == 0 || !valid_pa(l2_addr) {
        return Err(0x06);
    }
    let l2_desc = read_u64(l2_addr);
    match l2_desc & 0b11 {
        0b01 => {
            // 32MB L2 block descriptor
            let block_base = l2_desc & 0x0000_FFFF_FE00_0000;
            let page_off = va & 0x01FF_C000;
            Arm64LeafPte::parse_fields(l2_desc, block_base + page_off, device_mask).ok_or(0x06)
        }
        0b11 => {
            let l3_base = l2_desc & 0x0000_FFFF_FFFF_C000;
            let l3_addr = l3_base + l3_idx * 8;
            if l3_base == 0 || !valid_pa(l3_addr) {
                return Err(0x07);
            }
            let l3_desc = read_u64(l3_addr);
            Arm64LeafPte::from_raw(l3_desc, device_mask).ok_or(0x07)
        }
        _ => Err(0x06),
    }
}

/// Walk an ARM64 4KB stage-1 page table respecting `TCR_EL1` (`T0SZ` / `T1SZ`),
/// supporting 4-level (48-bit VA, e.g. Linux `T*SZ=16`), 3-level (39-bit VA, `T*SZ=25`),
/// and 2-level (`va_bits <= 30`), including L1 1 GiB and L2 2 MiB block descriptors.
pub fn walk_arm64_4k_with_dfsc<F, V>(
    ttbr_val: u64,
    va: u64,
    mair_el1: u64,
    tcr_el1: u64,
    mut read_u64: F,
    mut valid_pa: V,
) -> Result<Arm64LeafPte, u8>
where
    F: FnMut(u64) -> u64,
    V: FnMut(u64) -> bool,
{
    let is_high = (va >> 63) != 0;
    let raw_tsz = if is_high {
        ((tcr_el1 >> 16) & 0x3F) as u32
    } else {
        (tcr_el1 & 0x3F) as u32
    };
    let tsz = if raw_tsz == 0 { 16 } else { raw_tsz };
    let va_bits = 64u32.saturating_sub(tsz);
    // ARMv8-A 4KB stage-1 root table alignment: table size is `8 << root_bits` (min 64B).
    // Windows ARM64 winload.efi uses T0SZ/T1SZ=17 (47-bit VA -> 256-entry 2 KiB L0 table at +0x800!).
    let root_bits = if va_bits <= 30 {
        va_bits.saturating_sub(21).min(9)
    } else if va_bits <= 39 {
        (va_bits - 30).min(9)
    } else {
        (va_bits - 39).min(9)
    };
    let root_align = (8u64 << root_bits).max(64);
    let root_base = (ttbr_val & 0x0000_FFFF_FFFF_FFFF) & !(root_align - 1);
    let device_mask = device_attr_mask_from_mair(mair_el1);

    let root_dfsc = if va_bits <= 30 {
        0x06u8 // Level 2
    } else if va_bits <= 39 {
        0x05u8 // Level 1
    } else {
        0x04u8 // Level 0
    };
    if root_base == 0 || !valid_pa(root_base) {
        return Err(root_dfsc);
    }

    let (l2_base, l2_mask) = if va_bits <= 30 {
        let l2_bits = va_bits.saturating_sub(21).min(9);
        (root_base, (1u64 << l2_bits) - 1)
    } else {
        let (l1_base, l1_mask) = if va_bits <= 39 {
            let l1_bits = (va_bits - 30).min(9);
            (root_base, (1u64 << l1_bits) - 1)
        } else {
            let l0_bits = (va_bits - 39).min(9);
            let l0_mask = (1u64 << l0_bits) - 1;
            let l0_idx = (va >> 39) & l0_mask;
            let addr0 = root_base + l0_idx * 8;
            if !valid_pa(addr0) {
                return Err(0x04);
            }
            let l0_desc = read_u64(addr0);
            if (l0_desc & 0b11) != 0b11 {
                return Err(0x04);
            }
            (l0_desc & 0x0000_FFFF_FFFF_F000, 0x1FF)
        };
        let l1_idx = (va >> 30) & l1_mask;
        let addr1 = l1_base + l1_idx * 8;
        if l1_base == 0 || !valid_pa(addr1) {
            return Err(0x05);
        }
        let l1_desc = read_u64(addr1);
        match l1_desc & 0b11 {
            0b01 => {
                // 1 GiB L1 block descriptor
                let block_base = l1_desc & 0x0000_FFFF_C000_0000;
                let page_off = va & 0x3FFF_F000;
                return Arm64LeafPte::parse_fields(l1_desc, block_base + page_off, device_mask)
                    .ok_or(0x05);
            }
            0b11 => (l1_desc & 0x0000_FFFF_FFFF_F000, 0x1FF),
            _ => return Err(0x05),
        }
    };

    let l2_idx = (va >> 21) & l2_mask;
    let l2_addr = l2_base + l2_idx * 8;
    if l2_base == 0 || !valid_pa(l2_addr) {
        return Err(0x06);
    }
    let l2_desc = read_u64(l2_addr);
    match l2_desc & 0b11 {
        0b01 => {
            // 2 MiB L2 block descriptor
            let block_base = l2_desc & 0x0000_FFFF_FFE0_0000;
            let page_off = va & 0x001F_F000;
            Arm64LeafPte::parse_fields(l2_desc, block_base + page_off, device_mask).ok_or(0x06)
        }
        0b11 => {
            let l3_base = l2_desc & 0x0000_FFFF_FFFF_F000;
            let l3_idx = (va >> 12) & 0x1FF;
            let l3_addr = l3_base + l3_idx * 8;
            if l3_base == 0 || !valid_pa(l3_addr) {
                return Err(0x07);
            }
            let l3_desc = read_u64(l3_addr);
            Arm64LeafPte::from_raw_4k(l3_desc, device_mask).ok_or(0x07)
        }
        _ => Err(0x06),
    }
}

/// Walk an ARM64 stage-1 page table using the active granule (`4KB` or `16KB`) from `TCR_EL1`.
pub fn walk_arm64_with_dfsc<F, V>(
    ttbr_val: u64,
    va: u64,
    mair_el1: u64,
    tcr_el1: u64,
    read_u64: F,
    valid_pa: V,
) -> Result<(Arm64LeafPte, PageGranule), u8>
where
    F: FnMut(u64) -> u64,
    V: FnMut(u64) -> bool,
{
    let granule = granule_from_tcr(tcr_el1, (va >> 63) != 0);
    let leaf = match granule {
        PageGranule::Granule4K => {
            walk_arm64_4k_with_dfsc(ttbr_val, va, mair_el1, tcr_el1, read_u64, valid_pa)?
        }
        PageGranule::Granule16K => {
            walk_arm64_16k_with_dfsc(ttbr_val, va, mair_el1, tcr_el1, read_u64, valid_pa)?
        }
    };
    Ok((leaf, granule))
}

/// Walk an ARM64 16KB stage-1 page table respecting `TCR_EL1` (`T0SZ` / `T1SZ`).
pub fn walk_arm64_16k<F>(
    ttbr_val: u64,
    va: u64,
    mair_el1: u64,
    tcr_el1: u64,
    read_u64: F,
) -> Option<Arm64LeafPte>
where
    F: FnMut(u64) -> u64,
{
    walk_arm64_16k_with_dfsc(ttbr_val, va, mair_el1, tcr_el1, read_u64, |_| true).ok()
}

/// A 4KB-aligned x86_64 page table (512 entries).
#[repr(C, align(4096))]
#[derive(Clone, Copy)]
pub struct PageTable {
    pub entries: [u64; 512],
}

impl PageTable {
    pub const fn empty() -> Self {
        Self { entries: [0; 512] }
    }
}

/// Extract 9-bit x86_64 4-level paging indices from a canonical virtual address.
#[inline]
pub const fn x64_va_indices(va: u64) -> (usize, usize, usize, usize) {
    let pml4 = ((va >> 39) & 0x1FF) as usize;
    let pdpt = ((va >> 30) & 0x1FF) as usize;
    let pd = ((va >> 21) & 0x1FF) as usize;
    let pt = ((va >> 12) & 0x1FF) as usize;
    (pml4, pdpt, pd, pt)
}

/// Frame allocator interface for shadow page table pages.
pub trait FrameAllocator {
    fn alloc_table(&mut self) -> Option<*mut PageTable>;
    fn owns_table(&self, _ptr: *const PageTable) -> bool {
        true
    }
}

/// Fixed-capacity `no_std` bump allocator for Ring 0 shadow page tables.
pub struct StaticFrameAlloc<const N: usize> {
    pool: [PageTable; N],
    next: usize,
}

impl<const N: usize> StaticFrameAlloc<N> {
    pub const fn new() -> Self {
        Self {
            pool: [PageTable::empty(); N],
            next: 0,
        }
    }

    pub fn used(&self) -> usize {
        self.next
    }

    /// Reclaim all allocated child page tables while preserving slot 0 (the root PML4).
    pub fn reset_keeping_root(&mut self) {
        if self.next > 1 {
            self.next = 1;
        }
    }

    /// Reclaim all allocated page tables (used for dedicated user-space allocator).
    pub fn reset_all(&mut self) {
        self.next = 0;
    }

    #[inline]
    pub fn owns_table(&self, ptr: *const PageTable) -> bool {
        let start = self.pool.as_ptr() as usize;
        let end = unsafe { self.pool.as_ptr().add(N) } as usize;
        let p = ptr as usize;
        p >= start && p < end && ((p - start) % core::mem::size_of::<PageTable>()) == 0
    }
}

impl<const N: usize> FrameAllocator for StaticFrameAlloc<N> {
    fn alloc_table(&mut self) -> Option<*mut PageTable> {
        if self.next >= N {
            return None;
        }
        let idx = self.next;
        self.next += 1;
        self.pool[idx] = PageTable::empty();
        Some(&mut self.pool[idx] as *mut PageTable)
    }

    #[inline]
    fn owns_table(&self, ptr: *const PageTable) -> bool {
        StaticFrameAlloc::owns_table(self, ptr)
    }
}

/// Runtime-backed `no_std` bump allocator for Ring 0 shadow page tables (allocated via UEFI
/// `AllocatePages` below 4 GiB to keep `BOOTX64.EFI` tiny while scaling to 64+ ASID slots).
pub struct DynFrameAlloc {
    base: *mut PageTable,
    cap: usize,
    next: usize,
}

impl DynFrameAlloc {
    pub const fn empty() -> Self {
        Self {
            base: core::ptr::null_mut(),
            cap: 0,
            next: 0,
        }
    }

    pub fn init(&mut self, base: *mut PageTable, cap: usize) {
        self.base = base;
        self.cap = cap;
        self.next = 0;
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.next
    }

    #[inline]
    pub fn cap(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn reset_keeping_root(&mut self) {
        if self.next > 1 {
            self.next = 1;
        }
    }

    #[inline]
    pub fn reset_all(&mut self) {
        self.next = 0;
    }

    #[inline]
    pub fn owns_table(&self, ptr: *const PageTable) -> bool {
        if self.base.is_null() || self.cap == 0 {
            return false;
        }
        let start = self.base as usize;
        let end = unsafe { self.base.add(self.cap) } as usize;
        let p = ptr as usize;
        p >= start && p < end && ((p - start) % core::mem::size_of::<PageTable>()) == 0
    }
}

impl FrameAllocator for DynFrameAlloc {
    fn alloc_table(&mut self) -> Option<*mut PageTable> {
        if self.base.is_null() || self.next >= self.cap {
            return None;
        }
        let idx = self.next;
        self.next += 1;
        unsafe {
            let p = self.base.add(idx);
            core::ptr::write_bytes(p as *mut u8, 0, core::mem::size_of::<PageTable>());
            Some(p)
        }
    }

    #[inline]
    fn owns_table(&self, ptr: *const PageTable) -> bool {
        DynFrameAlloc::owns_table(self, ptr)
    }
}

/// Hardware shadow page table manager for a single guest address space (ASID -> PCID).
pub struct ShadowSpace {
    pub pml4: *mut PageTable,
    pub pcid: u16,
}

impl ShadowSpace {
    pub fn new(pml4: *mut PageTable, pcid: u16) -> Self {
        Self {
            pml4,
            pcid: pcid & 0x0FFF,
        }
    }

    /// Copy existing PML4 entries (e.g. UEFI identity map) into this shadow PML4 so
    /// the Ring 0 monitor remains mapped after switching `CR3`.
    ///
    /// # Safety
    /// `src_pml4` must point to a valid, readable 4KB-aligned PML4 table.
    pub unsafe fn copy_pml4_from(&mut self, src_pml4: *const PageTable) {
        unsafe {
            (*self.pml4).entries.copy_from_slice(&(*src_pml4).entries);
        }
    }

    /// Map a single 4KB guest page at `guest_va` (must be 4KB-aligned) into 1 x86_64 4KB PTE.
    ///
    /// # Safety
    /// Assumes identity-mapped (or direct-mapped) physical access to allocated `PageTable`s.
    pub unsafe fn map_4k_page<A: FrameAllocator>(
        &mut self,
        guest_va: u64,
        leaf: Arm64LeafPte,
        alloc: &mut A,
    ) -> Result<(), ()> {
        if (guest_va & (HOST_PAGE_SIZE - 1)) != 0 {
            return Err(());
        }
        let x64_pte = leaf.to_x64_pte_4k();
        let global_bit = if (guest_va >> 63) != 0 { 1u64 << 8 } else { 0 };
        let intermediate_flags = X64_PTE_PRESENT | X64_PTE_WRITABLE | X64_PTE_USER;
        let (i4, i3, i2, i1) = x64_va_indices(guest_va);
        let pdpt = unsafe { Self::get_or_alloc(self.pml4, i4, intermediate_flags, alloc, i4 != 0)? };
        let pd = unsafe { Self::get_or_alloc(pdpt, i3, intermediate_flags, alloc, true)? };
        let pt = unsafe { Self::get_or_alloc(pd, i2, intermediate_flags, alloc, true)? };
        unsafe {
            (*pt).entries[i1] = x64_pte | global_bit;
        }
        Ok(())
    }

    /// Unmap a single 4KB x86_64 shadow PTE at `guest_va`, refusing to modify unowned leaf tables.
    ///
    /// # Safety
    /// Assumes `pml4` and its child tables are valid and writable.
    pub unsafe fn unmap_4k_page_owned<F: Fn(*const PageTable) -> bool>(
        &mut self,
        guest_va: u64,
        owns_pt: F,
    ) -> bool {
        let page_va = guest_va & !(HOST_PAGE_SIZE - 1);
        let (i4, i3, i2, i1) = x64_va_indices(page_va);
        let e4 = unsafe { (*self.pml4).entries[i4] };
        if (e4 & X64_PTE_PRESENT) == 0 || (e4 & X64_PTE_PS) != 0 {
            return false;
        }
        let pdpt = (e4 & X64_PTE_ADDR_MASK) as *mut PageTable;
        let e3 = unsafe { (*pdpt).entries[i3] };
        if (e3 & X64_PTE_PRESENT) == 0 || (e3 & X64_PTE_PS) != 0 {
            return false;
        }
        let pd = (e3 & X64_PTE_ADDR_MASK) as *mut PageTable;
        let e2 = unsafe { (*pd).entries[i2] };
        if (e2 & X64_PTE_PRESENT) == 0 || (e2 & X64_PTE_PS) != 0 {
            return false;
        }
        let pt = (e2 & X64_PTE_ADDR_MASK) as *mut PageTable;
        if !owns_pt(pt) {
            return false;
        }
        if (unsafe { (*pt).entries[i1] } & X64_PTE_PRESENT) != 0 {
            unsafe {
                (*pt).entries[i1] = 0;
            }
            true
        } else {
            false
        }
    }

    /// Unmap a single 4KB x86_64 shadow PTE at `guest_va`.
    ///
    /// # Safety
    /// Assumes `pml4` and its child tables are valid and writable.
    pub unsafe fn unmap_4k_page(&mut self, guest_va: u64) -> bool {
        unsafe { self.unmap_4k_page_owned(guest_va, |_| true) }
    }

    /// Map a 16KB guest page at `guest_va` (must be 16KB-aligned) into 4 contiguous 4KB x86_64 PTEs.
    ///
    /// # Safety
    /// Assumes identity-mapped (or direct-mapped) physical access to allocated `PageTable`s.
    pub unsafe fn map_16k_page<A: FrameAllocator>(
        &mut self,
        guest_va: u64,
        leaf: Arm64LeafPte,
        alloc: &mut A,
    ) -> Result<(), ()> {
        if (guest_va & (GUEST_PAGE_SIZE - 1)) != 0 {
            return Err(());
        }
        let x64_ptes = leaf.to_x64_ptes();
        let global_bit = if (guest_va >> 63) != 0 { 1u64 << 8 } else { 0 };
        let intermediate_flags = X64_PTE_PRESENT | X64_PTE_WRITABLE | X64_PTE_USER;
        let (i4, i3, i2, i1) = x64_va_indices(guest_va);
        let pdpt = unsafe { Self::get_or_alloc(self.pml4, i4, intermediate_flags, alloc, i4 != 0)? };
        let pd = unsafe { Self::get_or_alloc(pdpt, i3, intermediate_flags, alloc, true)? };
        let pt = unsafe { Self::get_or_alloc(pd, i2, intermediate_flags, alloc, true)? };
        unsafe {
            (*pt).entries[i1] = x64_ptes[0] | global_bit;
            (*pt).entries[i1 + 1] = x64_ptes[1] | global_bit;
            (*pt).entries[i1 + 2] = x64_ptes[2] | global_bit;
            (*pt).entries[i1 + 3] = x64_ptes[3] | global_bit;
        }
        Ok(())
    }

    /// Unmap the 4 contiguous 4KB x86_64 shadow PTEs backing a 16KB guest page at `guest_va`,
    /// refusing to modify any leaf `PT` table that is not owned by the shadow allocator
    /// (e.g. shared UEFI identity page tables).
    ///
    /// # Safety
    /// Assumes `pml4` and its child tables are valid and writable.
    pub unsafe fn unmap_16k_page_owned<F: Fn(*const PageTable) -> bool>(
        &mut self,
        guest_va: u64,
        owns_pt: F,
    ) -> bool {
        let page_va = guest_va & !(GUEST_PAGE_SIZE - 1);
        let (i4, i3, i2, i1) = x64_va_indices(page_va);
        let e4 = unsafe { (*self.pml4).entries[i4] };
        if (e4 & X64_PTE_PRESENT) == 0 || (e4 & X64_PTE_PS) != 0 {
            return false;
        }
        let pdpt = (e4 & X64_PTE_ADDR_MASK) as *mut PageTable;
        let e3 = unsafe { (*pdpt).entries[i3] };
        if (e3 & X64_PTE_PRESENT) == 0 || (e3 & X64_PTE_PS) != 0 {
            return false;
        }
        let pd = (e3 & X64_PTE_ADDR_MASK) as *mut PageTable;
        let e2 = unsafe { (*pd).entries[i2] };
        if (e2 & X64_PTE_PRESENT) == 0 || (e2 & X64_PTE_PS) != 0 {
            return false;
        }
        let pt = (e2 & X64_PTE_ADDR_MASK) as *mut PageTable;
        if !owns_pt(pt) {
            return false;
        }
        let mut cleared = false;
        for d in 0..4 {
            if (unsafe { (*pt).entries[i1 + d] } & X64_PTE_PRESENT) != 0 {
                unsafe {
                    (*pt).entries[i1 + d] = 0;
                }
                cleared = true;
            }
        }
        cleared
    }

    /// Unmap the 4 contiguous 4KB x86_64 shadow PTEs backing a 16KB guest page at `guest_va`.
    /// Returns `true` if any shadow PTE was present and cleared.
    ///
    /// # Safety
    /// Assumes `pml4` and its child tables are valid and writable.
    pub unsafe fn unmap_16k_page(&mut self, guest_va: u64) -> bool {
        unsafe { self.unmap_16k_page_owned(guest_va, |_| true) }
    }

    /// Look up the 4KB x86_64 PTE for a given virtual address.
    ///
    /// # Safety
    /// Assumes `pml4` and its child tables are valid and readable.
    pub unsafe fn lookup_4k_pte(&self, va: u64) -> Option<u64> {
        let (i4, i3, i2, i1) = x64_va_indices(va);
        let e4 = unsafe { (*self.pml4).entries[i4] };
        if (e4 & X64_PTE_PRESENT) == 0 {
            return None;
        }
        let pdpt = (e4 & X64_PTE_ADDR_MASK) as *const PageTable;
        let e3 = unsafe { (*pdpt).entries[i3] };
        if (e3 & X64_PTE_PRESENT) == 0 {
            return None;
        }
        let pd = (e3 & X64_PTE_ADDR_MASK) as *const PageTable;
        let e2 = unsafe { (*pd).entries[i2] };
        if (e2 & X64_PTE_PRESENT) == 0 {
            return None;
        }
        let pt = (e2 & X64_PTE_ADDR_MASK) as *const PageTable;
        let e1 = unsafe { (*pt).entries[i1] };
        if (e1 & X64_PTE_PRESENT) == 0 {
            return None;
        }
        Some(e1)
    }

    unsafe fn get_or_alloc<A: FrameAllocator>(
        table: *mut PageTable,
        index: usize,
        flags: u64,
        alloc: &mut A,
        cow_unowned: bool,
    ) -> Result<*mut PageTable, ()> {
        let entry = unsafe { (*table).entries[index] };
        if (entry & X64_PTE_PRESENT) != 0 {
            // Never treat a 2MB/1GB huge-page leaf (PS=1) as a child page table!
            if (entry & X64_PTE_PS) != 0 {
                return Err(());
            }
            let existing = (entry & X64_PTE_ADDR_MASK) as *mut PageTable;
            if cow_unowned && !alloc.owns_table(existing) {
                let cloned = alloc.alloc_table().ok_or(())?;
                unsafe {
                    (*cloned).entries.copy_from_slice(&(*existing).entries);
                    let keep_flags = (entry & !X64_PTE_ADDR_MASK) | flags;
                    (*table).entries[index] = ((cloned as u64) & X64_PTE_ADDR_MASK) | keep_flags;
                }
                return Ok(cloned);
            }
            return Ok(existing);
        }
        let child = alloc.alloc_table().ok_or(())?;
        unsafe {
            (*table).entries[index] = ((child as u64) & X64_PTE_ADDR_MASK) | flags;
        }
        Ok(child)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(16384))]
    struct Arm16kTable([u64; 2048]);

    #[test]
    fn walks_arm64_16k_3level_table_and_maps_shadow_ptes() {
        let mut l1 = Arm16kTable([0; 2048]);
        let mut l2 = Arm16kTable([0; 2048]);
        let mut l3 = Arm16kTable([0; 2048]);

        let guest_va: u64 = 0xFFFF_FE00_0800_4000;
        let target_pa: u64 = 0x0000_0000_1234_4000;

        let l1_idx = ((guest_va >> 36) & 0x7FF) as usize;
        let l2_idx = ((guest_va >> 25) & 0x7FF) as usize;
        let l3_idx = ((guest_va >> 14) & 0x7FF) as usize;

        l1.0[l1_idx] = (l2.0.as_ptr() as u64) | 0b11;
        l2.0[l2_idx] = (l3.0.as_ptr() as u64) | 0b11;
        // AttrIdx 0 = Normal WB (0xFF), AttrIdx 1 = Device-nGnRnE (0x00)
        l3.0[l3_idx] = target_pa | (0 << 2) | (0b00 << 6) | 0b11;

        let mair = 0x0000_0000_0000_00FFu64;
        let leaf = walk_arm64_16k(l1.0.as_ptr() as u64, guest_va, mair, 0, |addr| unsafe {
            core::ptr::read_unaligned(addr as *const u64)
        })
        .expect("walk should succeed");
        let _ = (&l2.0[0], &l3.0[0]);

        assert_eq!(leaf.phys_addr, target_pa);
        assert!(leaf.writable);
        assert!(!leaf.user_accessible);
        assert!(!leaf.device_memory);

        let mut alloc: StaticFrameAlloc<8> = StaticFrameAlloc::new();
        let pml4 = alloc.alloc_table().unwrap();
        let mut space = ShadowSpace::new(pml4, 1);

        unsafe {
            space.map_16k_page(guest_va, leaf, &mut alloc).unwrap();
            for i in 0..4u64 {
                let pte = space.lookup_4k_pte(guest_va + i * 0x1000).unwrap();
                assert_eq!(pte & X64_PTE_ADDR_MASK, target_pa + i * 0x1000);
                assert_ne!(pte & X64_PTE_PRESENT, 0);
                assert_ne!(pte & X64_PTE_WRITABLE, 0);
                assert_eq!(pte & X64_PTE_PCD, 0);
            }
            assert!(space.unmap_16k_page(guest_va));
            for i in 0..4u64 {
                assert!(space.lookup_4k_pte(guest_va + i * 0x1000).is_none());
            }
        }
    }

    #[test]
    fn cow_clones_unowned_uefi_tables_and_protects_unowned_leaves_on_unmap() {
        // Simulate shared UEFI 4 KiB identity page tables outside our shadow FrameAllocator pool
        let mut uefi_pdpt = PageTable::empty();
        let mut uefi_pd = PageTable::empty();
        let mut uefi_pt = PageTable::empty();
        let va: u64 = 0x0000_0002_0000_4000;
        let (_, i3, i2, i1) = x64_va_indices(va);
        for d in 0..4 {
            uefi_pt.entries[i1 + d] = (va + (d as u64) * 0x1000) | X64_PTE_PRESENT | X64_PTE_WRITABLE;
        }
        uefi_pd.entries[i2] = (&mut uefi_pt as *mut PageTable as u64) | X64_PTE_PRESENT | X64_PTE_WRITABLE;
        uefi_pdpt.entries[i3] = (&mut uefi_pd as *mut PageTable as u64) | X64_PTE_PRESENT | X64_PTE_WRITABLE;

        let mut alloc: StaticFrameAlloc<8> = StaticFrameAlloc::new();
        let pml4 = alloc.alloc_table().unwrap();
        unsafe {
            (*pml4).entries[0] = (&mut uefi_pdpt as *mut PageTable as u64) | X64_PTE_PRESENT | X64_PTE_WRITABLE;
        }
        let mut space = ShadowSpace::new(pml4, 1);

        unsafe {
            // 1) User TLBI before any shadow map must NOT clear UEFI's unowned 4 KiB identity PTEs!
            assert!(!space.unmap_16k_page_owned(va, |pt| alloc.owns_table(pt)));
            assert_ne!(uefi_pt.entries[i1] & X64_PTE_PRESENT, 0);

            // 2) Mapping a shadow page must COW-clone PD and PT into `alloc` without mutating `uefi_pt`!
            let leaf = Arm64LeafPte {
                phys_addr: 0x0000_0003_5555_4000,
                writable: false,
                user_accessible: true,
                exec_el1: false,
                exec_el0: true,
                device_memory: false,
                attr_index: 0,
            };
            space.map_16k_page(va, leaf, &mut alloc).unwrap();
            assert_eq!(uefi_pt.entries[i1] & X64_PTE_ADDR_MASK, va);
            assert_eq!(space.lookup_4k_pte(va).unwrap() & X64_PTE_ADDR_MASK, 0x0000_0003_5555_4000);

            // 3) Now `unmap_16k_page_owned` succeeds on the shadow-owned PT while `uefi_pt` stays intact!
            assert!(space.unmap_16k_page_owned(va, |pt| alloc.owns_table(pt)));
            assert!(space.lookup_4k_pte(va).is_none());
            assert_eq!(uefi_pt.entries[i1] & X64_PTE_ADDR_MASK, va);
        }
    }

    #[test]
    fn t1sz_25_walk_returns_exact_dfsc_and_rejects_invalid_pa() {
        #[repr(C, align(16384))]
        struct Aligned16k(PageTable);

        let mut l1 = Aligned16k(PageTable::empty());
        let mut l2 = Aligned16k(PageTable::empty());
        let mut l3 = Aligned16k(PageTable::empty());
        let tcr_t1sz25: u64 = 25u64 << 16; // XNU 39-bit kernel VA
        let va: u64 = 0xFFFF_FE00_0000_4000; // l1_idx=0 (with l1_mask=7), l2_idx=0, l3_idx=1

        let l1_pa = core::ptr::addr_of_mut!(l1) as u64;
        let l2_pa = core::ptr::addr_of_mut!(l2) as u64;
        let l3_pa = core::ptr::addr_of_mut!(l3) as u64;
        let read_u64 = |addr: u64| unsafe { core::ptr::read_volatile(addr as *const u64) };
        let valid_all = |_addr: u64| true;

        // 1) L1 missing -> DFSC 0x05
        assert_eq!(walk_arm64_16k_with_dfsc(l1_pa, va, 0, tcr_t1sz25, read_u64, valid_all), Err(0x05));

        // 2) L1 present, L2 missing -> DFSC 0x06
        unsafe { core::ptr::write_volatile(&mut (*core::ptr::addr_of_mut!(l1)).0.entries[0], l2_pa | 0b11) };
        assert_eq!(walk_arm64_16k_with_dfsc(l1_pa, va, 0, tcr_t1sz25, read_u64, valid_all), Err(0x06));

        // 3) L2 present, L3 missing -> DFSC 0x07
        unsafe { core::ptr::write_volatile(&mut (*core::ptr::addr_of_mut!(l2)).0.entries[0], l3_pa | 0b11) };
        assert_eq!(walk_arm64_16k_with_dfsc(l1_pa, va, 0, tcr_t1sz25, read_u64, valid_all), Err(0x07));

        // 4) L3 valid leaf -> Ok
        unsafe {
            core::ptr::write_volatile(
                &mut (*core::ptr::addr_of_mut!(l3)).0.entries[1],
                0x0000_0003_1000_4000 | 0b11,
            );
        }
        let leaf = walk_arm64_16k_with_dfsc(l1_pa, va, 0, tcr_t1sz25, read_u64, valid_all).unwrap();
        assert_eq!(leaf.phys_addr, 0x0000_0003_1000_4000);

        // 5) Invalid intermediate PA rejected safely before deref -> Err(0x06)
        assert_eq!(
            walk_arm64_16k_with_dfsc(l1_pa, va, 0, tcr_t1sz25, read_u64, |pa| pa < l2_pa || pa >= l2_pa + 4096),
            Err(0x06)
        );
    }

    #[test]
    fn walks_arm64_4k_4level_linux_tables_blocks_and_maps_shadow_pte() {
        let mut l0 = PageTable::empty();
        let mut l1 = PageTable::empty();
        let mut l2 = PageTable::empty();
        let mut l3 = PageTable::empty();

        // Linux 48-bit VA, 4KB granule: T0SZ=16, T1SZ=16, TG0=0b00 (4K), TG1=0b10 (4K)
        let tcr_linux_4k: u64 = 16 | (16 << 16) | (0b00 << 14) | (0b10 << 30);
        assert_eq!(granule_from_tcr(tcr_linux_4k, false), PageGranule::Granule4K);
        assert_eq!(granule_from_tcr(tcr_linux_4k, true), PageGranule::Granule4K);

        let l0_pa = core::ptr::addr_of_mut!(l0) as u64;
        let l1_pa = core::ptr::addr_of_mut!(l1) as u64;
        let l2_pa = core::ptr::addr_of_mut!(l2) as u64;
        let l3_pa = core::ptr::addr_of_mut!(l3) as u64;

        let va_page: u64 = 0xFFFF_8000_8000_3000; // l0=256, l1=2, l2=0, l3=3
        let va_2m: u64 = 0xFFFF_8000_8020_5000;   // l0=256, l1=2, l2=1 (2 MiB block)
        let va_1g: u64 = 0xFFFF_8000_C000_7000;   // l0=256, l1=3 (1 GiB block)

        l0.entries[256] = l1_pa | 0b11;
        l1.entries[2] = l2_pa | 0b11;
        l1.entries[3] = 0x0000_0002_0000_0000 | 0b01; // 1 GiB block at 0x2_0000_0000
        l2.entries[0] = l3_pa | 0b11;
        l2.entries[1] = 0x0000_0002_4020_0000 | 0b01; // 2 MiB block at 0x2_4020_0000
        l3.entries[3] = 0x0000_0002_1234_5000 | 0b11; // 4 KiB page

        let read_u64 = |addr: u64| unsafe { core::ptr::read_volatile(addr as *const u64) };
        let (leaf_p, g_p) = walk_arm64_with_dfsc(l0_pa, va_page, 0xFF, tcr_linux_4k, read_u64, |_| true).unwrap();
        assert_eq!(g_p, PageGranule::Granule4K);
        assert_eq!(leaf_p.phys_addr, 0x0000_0002_1234_5000);

        let (leaf_2m, _) = walk_arm64_with_dfsc(l0_pa, va_2m, 0xFF, tcr_linux_4k, read_u64, |_| true).unwrap();
        assert_eq!(leaf_2m.phys_addr, 0x0000_0002_4020_5000);

        let (leaf_1g, _) = walk_arm64_with_dfsc(l0_pa, va_1g, 0xFF, tcr_linux_4k, read_u64, |_| true).unwrap();
        assert_eq!(leaf_1g.phys_addr, 0x0000_0002_0000_7000);

        let mut alloc: StaticFrameAlloc<16> = StaticFrameAlloc::new();
        let pml4 = alloc.alloc_table().unwrap();
        let mut space = ShadowSpace::new(pml4, 1);
        unsafe {
            space.map_4k_page(va_page, leaf_p, &mut alloc).unwrap();
            assert_eq!(space.lookup_4k_pte(va_page).unwrap() & X64_PTE_ADDR_MASK, 0x0000_0002_1234_5000);
            assert!(space.lookup_4k_pte(va_page + 0x1000).is_none());
            assert!(space.unmap_4k_page(va_page));
            assert!(space.lookup_4k_pte(va_page).is_none());
        }
    }
}
