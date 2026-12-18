#!/usr/bin/env python3
"""Generate a real 64-bit Arm64e Mach-O kernelcache test image for Phase 1.5:
- Builds a real 3-level ARM64 16KB page table (L1 -> L2 -> L3) in guest RAM
- Maps high virtual address 0xFFFF_FE00_0800_0000 -> 16KB physical data page
- Enables TTBR1_EL1 + SCTLR_EL1.M=1 (switching x86_64 CR3 to Shadow PML4)
- Dereferences 0xFFFF_FE00_0800_0000 via native LDR (triggers live Ring 0 #PF lazy 4x4KB mapping!)
- Exercises Direct Block Chaining via BL/B loop
"""
import struct
import sys

MH_MAGIC_64 = 0xFEEDFACF
CPU_TYPE_ARM64 = 0x0100000C
CPU_SUBTYPE_ARM64E = 2 | 0x80000000
MH_EXECUTE = 2

LC_SEGMENT_64 = 0x19
LC_UNIXTHREAD = 0x05
ARM_THREAD_STATE64 = 6


def movz(rd, imm16, shift=0):
    hw = shift // 16
    return 0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)


def movk(rd, imm16, shift=0):
    hw = shift // 16
    return 0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)


def mov_imm64(rd, val):
    insns = [movz(rd, val & 0xFFFF, 0)]
    for sh in (16, 32, 48):
        part = (val >> sh) & 0xFFFF
        if part:
            insns.append(movk(rd, part, sh))
    return insns


def add_imm(rd, rn, imm12, shift12=False):
    sh = 1 if shift12 else 0
    return 0x91000000 | (sh << 22) | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)


def orr_reg(rd, rn, rm):
    return 0xAA000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)


def ubfm64(rd, rn, immr, imms):
    return 0xD3400000 | ((immr & 0x3F) << 16) | ((imms & 0x3F) << 10) | ((rn & 31) << 5) | (rd & 31)


def lsr64(rd, rn, shift):
    return ubfm64(rd, rn, shift, 63)


def lsl64(rd, rn, shift):
    return ubfm64(rd, rn, (64 - shift) & 63, 63 - shift)


def str64_uoff(rt, rn, byte_off):
    imm12 = byte_off // 8
    return 0xF9000000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)


def ldr64_uoff(rt, rn, byte_off):
    imm12 = byte_off // 8
    return 0xF9400000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)


def ldr32_uoff(rt, rn, byte_off):
    imm12 = byte_off // 4
    return 0xB9400000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)


def adr(rd, byte_off):
    imm = byte_off & 0x1FFFFF
    immlo = imm & 0x3
    immhi = (imm >> 2) & 0x7FFFF
    return 0x10000000 | (immlo << 29) | (immhi << 5) | (rd & 31)


def b_rel(byte_off):
    return 0x14000000 | ((byte_off >> 2) & 0x03FFFFFF)


def bl_rel(byte_off):
    return 0x94000000 | ((byte_off >> 2) & 0x03FFFFFF)


def msr(op0, op1, crn, crm, op2, rt):
    o0 = op0 - 2
    return 0xD5100000 | (o0 << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | (rt & 31)


def mrs(op0, op1, crn, crm, op2, rt):
    o0 = op0 - 2
    return 0xD5300000 | (o0 << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | (rt & 31)


code = []

# Prologue: save X29, X30 and boot_args (X0 -> X20)
code.append(0xA9BF7BFD)        # STP X29, X30, [SP, #-16]!
code.append(orr_reg(20, 31, 0))  # MOV X20, X0

# Compute 16KB-aligned scratch base in X10:
# ADR X10, +0x7000 -> LSR #14 -> LSL #14 (guaranteed inside our 128KB image!)
code.append(adr(10, 0x7000))
code.append(lsr64(10, 10, 14))
code.append(lsl64(10, 10, 14))

# X10 = L1, X11 = L2 (+16KB), X12 = L3 (+32KB), X13 = DATA_PA (+48KB)
code.append(add_imm(11, 10, 4, shift12=True))
code.append(add_imm(12, 11, 4, shift12=True))
code.append(add_imm(13, 12, 4, shift12=True))

# Write magic 0xCAFE_BABE_1616_4000 to [DATA_PA + 0]
code.extend(mov_imm64(9, 0xCAFEBABE16164000))
code.append(str64_uoff(9, 13, 0))

# Build 3-level ARM64 16KB table for VA = 0xFFFF_FE00_0800_0000 (DATA_PA)
# and VA = 0xFFFF_FE00_0800_4000 -> PL011 UART MMIO (0x0900_0000):
#   l1_idx = 0x7E0 (off 0x3F00), l2_idx = 0x004 (off 0x0020), l3_idx = 0x000 (DATA), 0x001 (PL011)
code.append(movz(8, 0b11, 0))
code.append(orr_reg(9, 11, 8))        # L1 entry = L2 | 0b11
code.append(str64_uoff(9, 10, 0x3F00))
code.append(orr_reg(9, 12, 8))        # L2 entry = L3 | 0b11
code.append(str64_uoff(9, 11, 0x0020))
code.append(orr_reg(9, 13, 8))        # L3[0] = DATA_PA | 0b11 (AttrIdx=0 Normal WB)
code.append(str64_uoff(9, 12, 0x0000))
code.extend(mov_imm64(9, 0x09000003)) # L3[1] = 0x0900_0000 | 0b11 (PL011 UART MMIO)
code.append(str64_uoff(9, 12, 0x0008))

# Configure MAIR_EL1 = 0xFF (Attr0 = Normal WB), TTBR1_EL1 = L1, SCTLR_EL1 = 1 (MMU ON!)
code.append(movz(9, 0xFF, 0))
code.append(msr(3, 0, 10, 2, 0, 9))   # MSR MAIR_EL1, X9
code.append(msr(3, 0, 2, 0, 1, 10))   # MSR TTBR1_EL1, X10
code.append(movz(9, 1, 0))
code.append(msr(3, 0, 1, 0, 0, 9))    # MSR SCTLR_EL1, X9 -> activates Shadow CR3!

# Dereference HIGH VIRTUAL ADDRESS 0xFFFF_FE00_0800_0000 via native LDR!
# Triggers real hardware #PF -> Ring 0 IDT walks ARM64 16KB tables -> maps 4x4KB PTEs -> iretq!
code.extend(mov_imm64(14, 0xFFFFFE0008000000))
code.append(ldr64_uoff(1, 14, 0))     # X1 = *(u64*)0xFFFF_FE00_0800_0000 (0xCAFEBABE16164000!)
code.append(0xD508871F)               # TLBI VMALLE1 -> traps to monitor INVPCID!
code.append(orr_reg(21, 31, 1))       # Save X1 in X21 across print_str

# Placeholder for ADR X19, msg and BL print_str (patched once offsets are known)
adr_msg_idx = len(code)
code.append(0)
bl_print_idx = len(code)
code.append(0)

# Restore results: X0 = boot_args.rev/ver, X1 = high-VA magic, X2 = CNTVCT_EL0 (RDTSCP)
code.append(ldr32_uoff(0, 20, 0))
code.append(orr_reg(1, 31, 21))
code.append(mrs(3, 3, 14, 0, 2, 2))   # MRS X2, CNTVCT_EL0
code.append(0xA8C17BFD)               # LDP X29, X30, [SP], #16
code.append(0xD4400020)               # HLT #1

# print_str: outputs directly to PL011 UART MMIO @ 0xFFFF_FE00_0800_4000 (UARTDR +0x00)!
print_str_idx = len(code)
code.append(0xD503233F)               # PACIASP
code.extend(mov_imm64(15, 0xFFFFFE0008004000))  # X15 = PL011 UART virtual base
loop_idx = len(code)
code.append(0x38401660)               # LDRB W0, [X19], #1
code.append(0x34000060)               # CBZ  W0, +0x0C (RETAA)
code.append(0x390001E0)               # STRB W0, [X15, #0] -> PL011 UARTDR (#PF MMIO bridge -> COM1!)
code.append(b_rel((loop_idx - len(code)) * 4))
code.append(0xD65F0BFF)               # RETAA

msg_idx = len(code)
code[adr_msg_idx] = adr(19, (msg_idx - adr_msg_idx) * 4)
code[bl_print_idx] = bl_rel((print_str_idx - bl_print_idx) * 4)

msg = b"[xnu-stub-arm64e] Live Shadow MMU (#PF 16KB->4x4KB) + Direct Block Chaining OK!\n\0"
payload = b"".join(struct.pack("<I", w) for w in code) + msg

TEXT_OFFSET = 0x1000
TEXT_VMADDR = 0xFFFFFE0007004000
ENTRY_VMADDR = TEXT_VMADDR + TEXT_OFFSET
IMAGE_SIZE = 128 * 1024  # 128KB (gives plenty of 16KB-aligned scratch tables)

seg_cmd = struct.pack(
    "<II16sQQQQIIII",
    LC_SEGMENT_64,
    72,
    b"__TEXT".ljust(16, b"\0"),
    TEXT_VMADDR,
    IMAGE_SIZE,
    0,
    IMAGE_SIZE,
    5,
    5,
    0,
    0,
)

thread_state = struct.pack("<29QQQQQII", *([0] * 29), 0, 0, 0, ENTRY_VMADDR, 0, 0)
unixthread_cmd = struct.pack("<IIII", LC_UNIXTHREAD, 16 + len(thread_state), ARM_THREAD_STATE64, 68) + thread_state

cmds = seg_cmd + unixthread_cmd
header = struct.pack(
    "<IIIIIIII",
    MH_MAGIC_64,
    CPU_TYPE_ARM64,
    CPU_SUBTYPE_ARM64E,
    MH_EXECUTE,
    2,
    len(cmds),
    0,
    0,
)

image = bytearray(IMAGE_SIZE)
image[0:len(header)] = header
image[len(header):len(header) + len(cmds)] = cmds
image[TEXT_OFFSET:TEXT_OFFSET + len(payload)] = payload

out_path = sys.argv[1] if len(sys.argv) > 1 else "target/esp/EFI/Silica/kernelcache"
with open(out_path, "wb") as f:
    f.write(image)
print(f"Generated Arm64e Mach-O kernelcache: {out_path} ({len(image)} bytes)")
