# Arc 130V validation

The supplied ThinkPad results establish the PAT values, GuC readiness, BCS copy and fill, five-level PPGTT, and the RCS magenta draw from compiled AIR. The latest supplied run retired all probes without timeouts. It reported tex=false, blend=false, a8=false with pixels (0x00000000,0xff613f60,0xff204060) and rejected the local GOP entry before attempting a marker. The changes below still need a new bare-metal run. Host tests and QEMU cannot validate those operations. The host OS owns the live PCI device.

## Fast-Test on the ThinkPad

Press SPACE or G at the UEFI boot menu. The following are expected success lines, with angle brackets marking variable register and pixel values. The two PTE fields are independent even if a later candidate fails. The GOP line appears before the detailed BCS test lines.

```text
[intel-xe] PAT0=0x2 PAT1=0x3 PAT2=0x3e PAT3=0x3f
[intel-xe] GOP plane_surf=0xff600000 plane_ctl=0x84000008 live=0xff600000 stride=0x78 offset=0x0 surf_pte0=0x800003 off_pte0=<hex> surf_stage=ok page=0 entry=0x0 surf_rd=<hex> token=<hex> selected=0xff600000 rd=<hex> px=<hex> ok=true
[intel-xe]   BCS0 ggtt3=(true,0x3333130f,f=3,H=0xa8,T=0xa8) ppgtt=(true,0x55aa130f,f=4,H=0xe0,T=0xe0)
[intel-xe]   BCS0 blt: copy=(true,0x22aa77,H=0x130) fill=(true,0x11cc55,H=0x198) gop=(strip=true)
[intel-xe] RCS0 3D ppgtt=(true,0x3d3d130f) state_ok=true solid=true f=4/4 rt0=0xffff00ff H=0x650 T=0x650 IPEHR=<hex> ELST=<hex>
[intel-xe] RCS0 3D caps: solid=true tex=true blend=true a8=true fail_px=(0x0,0x0,0x0) timeout=false
[intel-xe] BCS_BLT(copy=true,fill=true) RCS_3D=true AIR_XE2=true
```

A successful badge shows magenta, blue and green from left to right. The state-only submission is 194 dwords ending at 0x330. The 200-dword magenta draw ends at 0x650. AIR_XE2 reports compilation and a valid RT EOT. RCS_3D requires the magenta readback and a live ring. A timeout stops all further use of the affected engine. A retired probe with incorrect pixels leaves the other independent probes available.

## Readback gates

The tests compare all 4096 scratch pixels. The last three use the new VA windows backed by monitor scratch during initialization. The GPU never executes arbitrary guest shader bytes.

| Gate | Readback |
| --- | --- |
| solid | Exact 0xffff00ff from the existing in-memory MTLB and LLVM fixture |
| tex | A 61×59 BGRA pattern with 256-byte pitch, tint (0.5, 0.25, 1, 1) and half-open scissor [1,2,60,58]. Inside, R=2x, G=32, B=4y, A=255. Outside, 0xff204060 |
| blend | Premultiplied RGBA (0.5, 0.25, 0.125, 0.5) over 0xff204060 gives 0xff906050 within one byte value per channel |
| a8 | Mask bytes 0, 128, 128, 255 repeat across each row. The same tint and background give 0xff204060, 0xff585058, 0xff585058, 0xff906050 within one byte value per channel |

The failure tuple holds the first mismatching texture, blend and glyph pixels, respectively. Zero also represents no mismatch or an unsubmitted test. Consult the booleans and timeout flag. The earlier rt0 field provides the solid sample.

### Isolating a failed draw

When any of the last three comparisons fails on a live ring, four extra scratch draws isolate the stages. This is the expected output if those separate checks succeed, with a tolerance of one per blended channel.

```text
[intel-xe] RCS0 isolate input00=Some(80804020) const_over00=Some(ff906050) raw12=Some(ff048008) fixed12=Some(ff048008)
```

input00 is unblended Input(0) at (0,0). const_over00 uses immediate color with the same SrcOver state and no SBE inputs. raw12 returns BTI 1 directly at (1,2) using interpolated UV. fixed12 uses the same sampler and immediate UV (1.5/61, 2.5/59). A correct fixed result with incorrect raw output implicates UV setup. A correct constant blend with incorrect input implicates vertex color. None means no sample was available. These draws never promote a capability.

The pretransformed VUE holds header, XYZW, RGBA and UV. SBE reads two attributes at offset one in 32-byte units, without swizzle or constant interpolation. WM enables linear pixel barycentrics. PS DW7[23:16] starts setup data at r3 after the 64-byte header and r1/r2 barycentrics. Xe2 normal dispatch packs five triples (base, first delta, second delta) per 64-byte GRF. RGBA starts at r3.0, r3.3, r3.6 and r3.9, U at r3.12 and V at r4.0. The old four-dword stride read the green base as red, consistent with the observed +65 red shift. See the [Gen20 payload layout notes](https://github.com/chaotic-cx/mesa-mirror/blob/main/src/intel/compiler/brw/brw_compile_fs.cpp#L868-L914).

The [Gen20 packets](https://raw.githubusercontent.com/chaotic-cx/mesa-mirror/main/src/intel/genxml/xe2.xml) inherit the [blend entry](https://raw.githubusercontent.com/chaotic-cx/mesa-mirror/main/src/intel/genxml/gen80.xml). Entry DW0 uses bit 31 for enable, bits 30:26 and 25:21 for RGB factors, 20:18 for ADD, 17:13 and 12:8 for alpha factors, 7:5 for ADD and zero write masks. DW1 enables pre/post clamp and leaves source-only clamp bit 4 clear. The existing SrcOver encoding matches these fields.

The PS table at 0x100 selects RT 0x600 and texture 0x640. Linear 2D surfaces use MOCS 3, no auxiliary mode, dimensions and pitch minus one, BGRA 0xc0 or A8 0x144. A8 selects zero RGB and alpha in the fourth response register. Sampler 0 at 0x200 uses normalized coordinates, clamp mode 2, LOD zero and nearest filtering for the probes. IGA decoded the production sampler descriptor 0x04420001 as SIMD16, BTI 1, sampler 0, two input GRFs r20–21 and four response GRFs r24–27. Intel iga64 with -p=XE2 disassembled and reassembled the three production kernels and constant, raw and fixed diagnostic variants byte for byte. This checks encoding only.

## GOP diagnosis

The ThinkPad reported surf_pte0=0x800003 for GGTT index 0xff600. The local address is 0x800000. GGTT bit 1 becomes PPGTT DM bit 11, while PPGTT write permission remains clear. See Intel's [entry bit definitions](https://github.com/intel/aubstream/blob/master/aub_mem_dump/page_table_entry_bits.h) and [Xe2 tests](https://github.com/intel/aubstream/blob/master/tests/unit_tests/xe2_hpg_core/page_table_tests_xe2_hpg_core.cpp). This yields 0x800819 for read-only PAT3 and 0x80081b after promotion. FAST_COLOR DW6[31] selects local (0) or system (1). Legacy FAST_COPY must prove DSM access through the markers. The prior surf_rd=0 and token=0 were unexecuted defaults.

All local pages must match the contiguous BAR2-relative span. A mixed domain or dsm-offset mismatch reports the page and entry. Both ends must pass CPU-to-BCS markers, followed by revalidation of every leaf before promotion, a reverse marker, restoration and re-read. On success surf_rd and token retain the first marker pair, while rd and px show the restored background. On failure surf_stage identifies the failed comparison. A mismatch keeps shadow presentation available. A real BCS timeout disables the engine. Direct presentation also requires matching base and stride, scale 1 and BGRA. No display registers or low GGTT entries are written.

## macOS telemetry

A normal boot emits a line on the first completed operation of each GPU kind and every 500 counted operations. Example counts are illustrative.

```text
[metal-gpu] draws=1 bcs_fill=1 bcs_copy=0 rcs_solid=0 rcs_tex=0 rcs_a8=0 sw_fallback=0
[metal-gpu] draws=500 bcs_fill=40 bcs_copy=60 rcs_solid=25 rcs_tex=210 rcs_a8=100 sw_fallback=65
```

Counts represent clears, uploads, quads and software triangles. A nonzero GPU count requires a completed guest operation. Boot probes and the badge do not increment these counters. BGRA clears use BCS. Opaque fills and exact untinted copies prefer BCS at 1024 pixels. Translucent solids and BGRA textures use RCS at 512 pixels, A8 glyphs at 64 pixels. Scaled draws select linear filtering. A recognized constant premultiplied color in the 48-byte XYZW/RGBA/UV layout modulates the texture. Other layouts retain the existing opacity or neutral tint. Unsupported formats, aliases and unready capabilities use software. The APV decoder recognizes buffer uploads (0x12c), including uniform BGRA uploads eligible for BCS fill, and texture copies (0x12f/0x130). No independent fillBuffer packet layout was established from the guest trace.

A 15-second headless SMP=1 QEMU run should show `[intel-xe] No Intel GPU found on PCI bus 0 (software Metal active)`, Darwin 24.5.0 and launchd. Resolved lazy shadow page faults and guest data aborts dispatched to VBAR are expected. An additional 110-second instrumented boot reached Metal draws, uploads and 20 logged SWAPs at 1280×800. Those swaps used 0x62336138 (BGR10), which must stay in software. A successful QEMU boot therefore does not establish hardware acceleration or full-screen BGRA use by WindowServer. Check actual SWAP formats and GPU counters together on the ThinkPad.

## Memory and submission

The four-MiB DMA map is tested in crates/monitor/src/xe2_3d.rs. BCS uses 0x200000..0x287000 for tables. RCS keeps 0x290000..0x295000 for the existing PML5 → PML4 → PDPT → PD → PT and scratch mapping. PD entries 32–47 and 64–79 point at 0x298000..0x2a8000 and 0x2a8000..0x2b8000. These provide 32 MiB each at 0x04000000 and 0x08000000. The sorted destination PFN snapshot occupies 0x2b8000..0x2bc000. A/B contexts start at 0x300000 and 0x340000. Ring, fence, state, ISA, vertices, scratch RT and texture start at 0x380000, 0x381000, 0x390000, 0x3a0000, 0x3b0000, 0x3c0000 and 0x3d0000. The last byte is 0x3d3fff. GGTT writes start at 0x10000000. Execlist flags remain 0x319.

Each validated 16 KiB guest page supplies four 4 KiB PTEs. The 32 MiB cap includes pitch and base offset, so a packed 4096×4096 BGRA surface exceeds the window. Guest submission flushes source and affected destination pages, invalidates the TLB, flushes the render target and waits for the fence and ring head. CPU cache lines covering the destination are invalidated afterward. There is no production per-pixel output check. The throughput and visual fidelity of the new paths remain unmeasured on silicon.
