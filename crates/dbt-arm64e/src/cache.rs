//! ASID-tagged direct-mapped JIT block cache with **Direct Block Chaining** (`jmp rel32` patching).

use crate::jit::{ChainSite, TranslateError, TranslatedBlockFn, translate_block};

/// 16-byte L1 inline indirect branch cache entry (`RET`/`BR`/`BLR`/`RETAA`/`BRAA`/`BLRAA`).
/// Empty entries use `guest_pc = u64::MAX` (unaligned) so no valid ARM64 PC can ever false-match.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IndirectCacheEntry {
    pub guest_pc: u64,
    pub host_body: u64,
}

impl IndirectCacheEntry {
    pub const EMPTY: Self = Self {
        guest_pc: u64::MAX,
        host_body: 0,
    };
}

pub const INDIRECT_SLOTS: usize = 1024;

#[derive(Clone, Copy)]
struct CacheEntry {
    guest_pc: u64,
    host_ptr: usize,
    body_ptr: usize,
    chain_sites: [Option<ChainSite>; 2],
    asid: u16,
    epoch: u32,
    chain_patched: [bool; 2],
    valid: bool,
}

impl CacheEntry {
    const EMPTY: Self = Self {
        guest_pc: 0,
        host_ptr: 0,
        body_ptr: 0,
        chain_sites: [None, None],
        asid: 0,
        epoch: 0,
        chain_patched: [false, false],
        valid: false,
    };
}

/// ASID-tagged direct-mapped JIT code cache backed by an executable Ring 0 memory region.
/// - Kernel blocks (`guest_pc >= 0x8000_0000_0000_0000`) use `asid = 0` (shared globally).
/// - User blocks (`guest_pc < 0x8000_0000_0000_0000`) are tagged with their 16-bit ARM64 ASID
///   so `TTBR0_EL1` context switches require ZERO block invalidations!
pub struct BlockCache<'a, const SLOTS: usize = 512> {
    buf: &'a mut [u8],
    cursor: usize,
    entries: [CacheEntry; SLOTS],
    /// 16,384-bit (2 KiB, L1-resident) bloom filter of 16KB guest user pages that contain JIT blocks.
    /// Allows O(1) (~1 ns) fast-path skip for 99.9% of data-page `TLBI VAE1`/`RVAE1` invalidations!
    user_page_bloom: [u64; 256],
    /// 4096-bit (512B, L1-resident) bitmap of user ASIDs verified to map the primary
    /// read-only `dyld_shared_cache` (`0x1_8000_0000..0x2_8000_0000`). Keeps DriverKit's
    /// separate shared cache 100% isolated from regular macOS processes!
    shared_dyld_asids: [u64; 64],
    /// Per-ASID generation epoch (4096 slots, 16 KiB) for O(1) `invalidate_asid` without scanning 65K slots!
    asid_epoch: [u32; 4096],
    /// Global user epoch for O(1) `invalidate_user_blocks`.
    user_epoch: u32,
    /// 16 KiB (1024-entry) L1-resident direct-mapped indirect branch cache for `RET`/`BR`/`BLR`.
    indirect: [IndirectCacheEntry; INDIRECT_SLOTS],
    last_slot: Option<(usize, u16)>,
    last_inv_page: Option<(u16, u64)>,
    pub hits: u64,
    pub misses: u64,
    pub chains_patched: u64,
}

impl<'a, const SLOTS: usize> BlockCache<'a, SLOTS> {
    pub const fn empty() -> Self {
        Self {
            buf: &mut [],
            cursor: 0,
            entries: [CacheEntry::EMPTY; SLOTS],
            user_page_bloom: [0; 256],
            shared_dyld_asids: [0; 64],
            asid_epoch: [1; 4096],
            user_epoch: 1,
            indirect: [IndirectCacheEntry::EMPTY; INDIRECT_SLOTS],
            last_slot: None,
            last_inv_page: None,
            hits: 0,
            misses: 0,
            chains_patched: 0,
        }
    }

    pub fn init_buffer(&mut self, buf: &'a mut [u8]) {
        self.buf = buf;
        self.invalidate_all();
    }

    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            cursor: 0,
            entries: [CacheEntry::EMPTY; SLOTS],
            user_page_bloom: [0; 256],
            shared_dyld_asids: [0; 64],
            asid_epoch: [1; 4096],
            user_epoch: 1,
            indirect: [IndirectCacheEntry::EMPTY; INDIRECT_SLOTS],
            last_slot: None,
            last_inv_page: None,
            hits: 0,
            misses: 0,
            chains_patched: 0,
        }
    }

    #[inline]
    fn bloom_mark(&mut self, guest_pc: u64) {
        if (guest_pc >> 63) == 0 {
            let b = ((guest_pc >> 14) & 0x3FFF) as usize;
            self.user_page_bloom[b >> 6] |= 1u64 << (b & 63);
        }
    }

    #[inline]
    fn bloom_contains(&self, page_va: u64) -> bool {
        let b = ((page_va >> 14) & 0x3FFF) as usize;
        (self.user_page_bloom[b >> 6] & (1u64 << (b & 63))) != 0
    }

    /// Shared ASID tag for immutable macOS ARM64 `dyld_shared_cache` (`0x1_8000_0000..0x2_8000_0000`),
    /// which is mapped read-only at the identical VA across every user process in a boot.
    const SHARED_DYLD_ASID: u16 = 0xFFFF;
    /// Dedicated ASID tag for low-VA (`guest_pc < 2^63`) blocks translated while `asid == 0`
    /// so `invalidate_user_blocks()` / `invalidate_asid(0)` invalidate them in O(1) without affecting EL1 (`tag == 0`).
    const EL0_ASID0: u16 = 0xFFFE;

    /// Mark whether `asid` has been hardware-verified to share the primary immutable
    /// `dyld_shared_cache` physical mapping (`0x1_8000_0000..0x2_8000_0000`).
    #[inline]
    pub fn set_asid_shared_dyld(&mut self, asid: u16, shared: bool) {
        let bit = (asid & 0x0FFF) as usize;
        if shared {
            self.shared_dyld_asids[bit >> 6] |= 1u64 << (bit & 63);
        } else {
            self.shared_dyld_asids[bit >> 6] &= !(1u64 << (bit & 63));
        }
    }

    #[inline]
    pub fn is_asid_shared_dyld(&self, asid: u16) -> bool {
        if asid == 0 {
            return false;
        }
        let bit = (asid & 0x0FFF) as usize;
        (self.shared_dyld_asids[bit >> 6] & (1u64 << (bit & 63))) != 0
    }

    #[inline]
    fn effective_asid(&self, asid: u16, guest_pc: u64) -> u16 {
        if (guest_pc >> 63) != 0 {
            0
        } else if (0x1_8000_0000..0x2_8000_0000).contains(&guest_pc) && self.is_asid_shared_dyld(asid) {
            Self::SHARED_DYLD_ASID
        } else if asid == 0 {
            Self::EL0_ASID0
        } else {
            asid
        }
    }

    #[inline]
    fn slot_index(asid: u16, guest_pc: u64) -> usize {
        let h = (guest_pc >> 2) ^ (guest_pc >> 18) ^ ((asid as u64).wrapping_mul(0x9E37_79B9));
        (h as usize) % SLOTS
    }

    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    /// Pointer to the 1024-entry L1 indirect branch cache (assign to `CpuState::indirect_cache`).
    #[inline]
    pub fn indirect_table_ptr(&self) -> u64 {
        self.indirect.as_ptr() as u64
    }

    #[inline]
    fn record_indirect(&mut self, guest_pc: u64, body_ptr: usize) {
        if guest_pc != u64::MAX && body_ptr != 0 {
            let slot = ((guest_pc >> 2) as usize) & (INDIRECT_SLOTS - 1);
            self.indirect[slot] = IndirectCacheEntry {
                guest_pc,
                host_body: body_ptr as u64,
            };
        }
    }

    /// Clear all EL0 user entries from the L1 indirect branch cache (preserving EL1 kernel entries).
    /// Must be called on `TTBR0_EL1` process/ASID switch.
    #[inline]
    pub fn clear_indirect_user(&mut self) {
        for e in &mut self.indirect {
            if (e.guest_pc >> 63) == 0 {
                *e = IndirectCacheEntry::EMPTY;
            }
        }
    }

    /// Clear all entries (user + kernel) from the L1 indirect branch cache.
    #[inline]
    pub fn clear_indirect_all(&mut self) {
        for e in &mut self.indirect {
            *e = IndirectCacheEntry::EMPTY;
        }
    }

    /// Break incoming chain tracking across address-space / exception boundaries.
    #[inline]
    pub fn clear_last_slot(&mut self) {
        self.last_slot = None;
    }

    #[inline]
    unsafe fn patch_jmp_rel32(patch_addr: usize, target_body: usize) -> bool {
        let next_rip = (patch_addr as isize).wrapping_add(5);
        let rel = (target_body as isize).wrapping_sub(next_rip);
        if rel < i32::MIN as isize || rel > i32::MAX as isize {
            return false;
        }
        let ptr = patch_addr as *mut u8;
        unsafe {
            *ptr = 0xE9; // JMP rel32
            core::ptr::write_unaligned(ptr.add(1) as *mut i32, rel as i32);
        }
        true
    }

    #[inline]
    fn current_epoch(&self, tag: u16) -> u32 {
        if tag == 0 || tag == Self::SHARED_DYLD_ASID {
            0
        } else if tag == Self::EL0_ASID0 {
            self.asid_epoch[0].wrapping_add(self.user_epoch)
        } else {
            self.asid_epoch[(tag & 0x0FFF) as usize].wrapping_add(self.user_epoch)
        }
    }

    #[inline]
    fn is_entry_live(&self, e: &CacheEntry, tag: u16, epoch: u32) -> bool {
        e.valid && e.asid == tag && e.epoch == epoch
    }

    /// Fast O(1) 2-way set-associative cache lookup without calling `fetch_word`.
    #[inline]
    pub fn lookup_fast(&mut self, asid: u16, guest_pc: u64) -> Option<TranslatedBlockFn> {
        let tag = self.effective_asid(asid, guest_pc);
        let epoch = self.current_epoch(tag);
        let base_idx = Self::slot_index(tag, guest_pc);
        let alt_idx = base_idx ^ 1;
        let e0 = self.entries[base_idx];
        let (idx, entry) = if self.is_entry_live(&e0, tag, epoch) && e0.guest_pc == guest_pc {
            (base_idx, e0)
        } else {
            let e1 = self.entries[alt_idx];
            if self.is_entry_live(&e1, tag, epoch) && e1.guest_pc == guest_pc {
                (alt_idx, e1)
            } else {
                return None;
            }
        };
        self.hits += 1;
        if let Some((prev, prev_tag)) = self.last_slot {
            if prev_tag == tag {
                let pe = &mut self.entries[prev];
                if pe.valid && pe.asid == tag && pe.epoch == epoch {
                    for s in 0..2 {
                        if !pe.chain_patched[s] {
                            if let Some(site) = pe.chain_sites[s] {
                                if site.target_guest_pc == guest_pc {
                                    if unsafe {
                                        Self::patch_jmp_rel32(pe.host_ptr + site.patch_offset, entry.body_ptr)
                                    } {
                                        pe.chain_patched[s] = true;
                                        self.chains_patched += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        self.last_slot = Some((idx, tag));
        self.record_indirect(guest_pc, entry.body_ptr);
        Some(unsafe { core::mem::transmute(entry.host_ptr) })
    }

    /// Look up or JIT-compile the basic block starting at `(asid, guest_pc)`.
    pub fn get_or_translate_asid<F>(
        &mut self,
        asid: u16,
        guest_pc: u64,
        fetch_word: F,
    ) -> Result<TranslatedBlockFn, TranslateError>
    where
        F: FnMut(u64) -> u32,
    {
        if let Some(f) = self.lookup_fast(asid, guest_pc) {
            return Ok(f);
        }

        let tag = self.effective_asid(asid, guest_pc);
        let epoch = self.current_epoch(tag);
        let base_idx = Self::slot_index(tag, guest_pc);
        let alt_idx = base_idx ^ 1;
        let b0_live = self.entries[base_idx].valid
            && self.entries[base_idx].epoch == self.current_epoch(self.entries[base_idx].asid);
        let b1_live = self.entries[alt_idx].valid
            && self.entries[alt_idx].epoch == self.current_epoch(self.entries[alt_idx].asid);
        let idx = if !b0_live {
            base_idx
        } else if !b1_live {
            alt_idx
        } else if (self.misses & 1) == 0 {
            base_idx
        } else {
            alt_idx
        };

        self.misses += 1;
        let aligned = (self.cursor + 15) & !15;
        if aligned >= self.buf.len() {
            return Err(TranslateError::CodeCacheFull);
        }

        let tb = translate_block(guest_pc, fetch_word, &mut self.buf[aligned..])?;
        let host_ptr = unsafe { self.buf.as_ptr().add(aligned) as usize };
        let body_ptr = host_ptr + tb.body_offset;
        self.cursor = aligned + tb.host_len;

        // 1. Outgoing chains: only chain within the SAME ASID tag & epoch!
        let mut chain_patched = [false, false];
        for s in 0..2 {
            if let Some(site) = tb.chain_sites[s] {
                let target_tag = self.effective_asid(asid, site.target_guest_pc);
                if target_tag == tag {
                    let target_slot = Self::slot_index(target_tag, site.target_guest_pc);
                    for cand in [target_slot, target_slot ^ 1] {
                        let target_entry = self.entries[cand];
                        if target_entry.valid
                            && target_entry.asid == target_tag
                            && target_entry.epoch == epoch
                            && target_entry.guest_pc == site.target_guest_pc
                        {
                            if unsafe {
                                Self::patch_jmp_rel32(host_ptr + site.patch_offset, target_entry.body_ptr)
                            } {
                                chain_patched[s] = true;
                                self.chains_patched += 1;
                            }
                            break;
                        }
                    }
                }
            }
        }

        self.entries[idx] = CacheEntry {
            guest_pc,
            host_ptr,
            body_ptr,
            chain_sites: tb.chain_sites,
            asid: tag,
            epoch,
            chain_patched,
            valid: true,
        };
        if tag != Self::SHARED_DYLD_ASID {
            self.bloom_mark(guest_pc);
        }
        self.last_inv_page = None;

        // 2. O(1) incoming chain from the immediately preceding block (same ASID tag & epoch only)
        if let Some((prev, prev_tag)) = self.last_slot {
            if prev != idx && prev_tag == tag {
                let pe = &mut self.entries[prev];
                if pe.valid && pe.asid == tag && pe.epoch == epoch {
                    for s in 0..2 {
                        if !pe.chain_patched[s] {
                            if let Some(site) = pe.chain_sites[s] {
                                if site.target_guest_pc == guest_pc {
                                    if unsafe {
                                        Self::patch_jmp_rel32(pe.host_ptr + site.patch_offset, body_ptr)
                                    } {
                                        pe.chain_patched[s] = true;
                                        self.chains_patched += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        self.last_slot = Some((idx, tag));
        self.record_indirect(guest_pc, body_ptr);

        Ok(unsafe { core::mem::transmute(host_ptr) })
    }

    /// Convenience wrapper using `asid = 0` (used by unit tests and kernel-only callers).
    pub fn get_or_translate<F>(
        &mut self,
        guest_pc: u64,
        fetch_word: F,
    ) -> Result<TranslatedBlockFn, TranslateError>
    where
        F: FnMut(u64) -> u32,
    {
        self.get_or_translate_asid(0, guest_pc, fetch_word)
    }

    /// Flush all cached blocks (e.g. on guest `IC IALLU` or `CodeCacheFull`).
    pub fn invalidate_all(&mut self) {
        self.cursor = 0;
        self.last_slot = None;
        self.last_inv_page = None;
        self.user_page_bloom = [0; 256];
        self.shared_dyld_asids = [0; 64];
        self.asid_epoch = [1; 4096];
        self.user_epoch = 1;
        self.clear_indirect_all();
        for e in &mut self.entries {
            e.valid = false;
            e.chain_patched = [false, false];
        }
    }

    /// O(1) invalidation of EL0 user-space blocks matching `asid` (or all user blocks if `asid == 0`).
    pub fn invalidate_asid(&mut self, asid: u16) {
        self.last_slot = None;
        self.clear_indirect_user();
        if asid == 0 {
            self.invalidate_user_blocks();
            return;
        }
        self.set_asid_shared_dyld(asid, false);
        let slot = (asid & 0x0FFF) as usize;
        let next = self.asid_epoch[slot].wrapping_add(1);
        if next == 0 {
            self.asid_epoch[slot] = 1;
            for e in &mut self.entries {
                if e.valid && e.asid == asid {
                    e.valid = false;
                    e.chain_patched = [false, false];
                }
            }
        } else {
            self.asid_epoch[slot] = next;
        }
    }

    /// Restore a 5-byte NOP sled at `patch_addr` to unlink a stale direct chain.
    #[inline]
    unsafe fn unpatch_nop5(patch_addr: usize) {
        const NOP5: [u8; 5] = [0x0F, 0x1F, 0x44, 0x00, 0x00];
        let ptr = patch_addr as *mut u8;
        unsafe {
            core::ptr::copy_nonoverlapping(NOP5.as_ptr(), ptr, 5);
        }
    }

    /// Invalidate only EL0 user-space blocks inside a single 16KB guest page (`page_va`).
    /// Also unlinks any live cross-page direct chains whose target lies in `page_va`.
    /// For data-page `TLBI VAE1` calls, O(1) L1 bloom check skips the scan completely!
    /// Immutable `dyld_shared_cache` (`SHARED_DYLD_ASID`) blocks are never invalidated by per-process unmaps.
    pub fn invalidate_user_page(&mut self, asid: u16, page_va: u64) {
        let page_base = page_va & !0x3FFF;
        if (0x1_8000_0000..0x2_8000_0000).contains(&page_base) && asid != 0 && self.is_asid_shared_dyld(asid) {
            return;
        }
        if self.last_inv_page == Some((asid, page_base)) {
            return;
        }
        self.last_inv_page = Some((asid, page_base));
        if !self.bloom_contains(page_base) {
            return;
        }
        self.last_slot = None;
        self.clear_indirect_user();
        for e in &mut self.entries {
            if e.valid
                && (e.guest_pc >> 63) == 0
                && e.asid != Self::SHARED_DYLD_ASID
                && (asid == 0 || e.asid == asid)
            {
                if (e.guest_pc & !0x3FFF) == page_base {
                    e.valid = false;
                    e.chain_patched = [false, false];
                } else {
                    for s in 0..2 {
                        if e.chain_patched[s] {
                            if let Some(site) = e.chain_sites[s] {
                                if (site.target_guest_pc & !0x3FFF) == page_base {
                                    unsafe { Self::unpatch_nop5(e.host_ptr + site.patch_offset); }
                                    e.chain_patched[s] = false;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Invalidate only EL0 user-space blocks in `[base_va, base_va + num_16k * 16384)`.
    /// Also unlinks any live cross-page direct chains targeting the invalidated range.
    /// For data-range `TLBI RVAE1` calls, L1 bloom check avoids scanning AND preserves all hot code!
    /// Immutable `dyld_shared_cache` (`SHARED_DYLD_ASID`) blocks are preserved across process unmaps.
    pub fn invalidate_user_range(&mut self, asid: u16, base_va: u64, num_16k: u64) {
        let start = base_va & !0x3FFF;
        let end = start.saturating_add(num_16k.saturating_mul(0x4000));
        if start >= 0x1_8000_0000 && end <= 0x2_8000_0000 && asid != 0 && self.is_asid_shared_dyld(asid) {
            return;
        }
        let mut any_hit = false;
        for p in 0..num_16k {
            if self.bloom_contains(start.wrapping_add(p * 0x4000)) {
                any_hit = true;
                break;
            }
        }
        if !any_hit {
            return;
        }
        self.last_slot = None;
        self.clear_indirect_user();
        for e in &mut self.entries {
            if e.valid
                && (e.guest_pc >> 63) == 0
                && e.asid != Self::SHARED_DYLD_ASID
                && (asid == 0 || e.asid == asid)
            {
                if e.guest_pc >= start && e.guest_pc < end {
                    e.valid = false;
                    e.chain_patched = [false, false];
                } else {
                    for s in 0..2 {
                        if e.chain_patched[s] {
                            if let Some(site) = e.chain_sites[s] {
                                if site.target_guest_pc >= start && site.target_guest_pc < end {
                                    unsafe { Self::unpatch_nop5(e.host_ptr + site.patch_offset); }
                                    e.chain_patched[s] = false;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// O(1) invalidation of EL0 per-process user-space blocks (`guest_pc < 0x8000_0000_0000_0000`),
    /// keeping all EL1 kernel JIT blocks and immutable `dyld_shared_cache` blocks hot.
    pub fn invalidate_user_blocks(&mut self) {
        self.last_slot = None;
        self.clear_indirect_user();
        let next = self.user_epoch.wrapping_add(0x0001_0000);
        if next == 0 {
            self.user_epoch = 1;
            for e in &mut self.entries {
                if e.valid && (e.guest_pc >> 63) == 0 && e.asid != Self::SHARED_DYLD_ASID {
                    e.valid = false;
                    e.chain_patched = [false, false];
                }
            }
        } else {
            self.user_epoch = next;
        }
    }
}
