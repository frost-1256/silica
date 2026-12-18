#!/usr/bin/env python3
"""Extract kernelcache.release.vma2 and DeviceTree.vma2 from a UniversalMac IPSW.

Usage:
  python3 scripts/extract-ipsw.py /path/to/UniversalMac_15.5_24F74_Restore.ipsw
"""
import os
import shutil
import subprocess
import sys
import zipfile


def read_der_tlv(data: bytes, offset: int):
    tag = data[offset]
    offset += 1
    first_len = data[offset]
    offset += 1
    if first_len < 0x80:
        length = first_len
    else:
        nbytes = first_len & 0x7F
        length = int.from_bytes(data[offset : offset + nbytes], "big")
        offset += nbytes
    val = data[offset : offset + length]
    return tag, val, offset + length


def unwrap_im4p(raw: bytes) -> tuple[str, bytes]:
    """Unwrap an ASN.1/DER IM4P container and return (fourcc_type, payload_bytes)."""
    tag, seq, _ = read_der_tlv(raw, 0)
    if tag != 0x30:
        raise ValueError(f"Expected ASN.1 SEQUENCE (0x30), got {tag:#x}")
    pos = 0
    _, magic, pos = read_der_tlv(seq, pos)
    if magic != b"IM4P":
        raise ValueError(f"Expected IM4P magic, got {magic!r}")
    _, fourcc, pos = read_der_tlv(seq, pos)
    _, _desc, pos = read_der_tlv(seq, pos)
    _, payload, pos = read_der_tlv(seq, pos)
    return fourcc.decode("ascii", errors="replace"), payload


def decompress_if_lzfse(payload: bytes) -> bytes:
    """Decompress Apple LZFSE/LZVN (`bvx1`/`bvx2`/`bvxn`/`bvx-`/`bv41`) payload if compressed."""
    if payload[:4] in (b"bvx1", b"bvx2", b"bvxn", b"bvx-", b"bv41"):
        lzfse_bin = shutil.which("lzfse")
        if lzfse_bin:
            cmd = [lzfse_bin, "-decode"]
        else:
            cmd = ["nix", "run", "nixpkgs#lzfse", "--", "-decode"]
        print(f"  Decompressing LZFSE ({len(payload)} bytes) via {' '.join(cmd)} ...")
        proc = subprocess.run(cmd, input=payload, capture_output=True, check=True)
        return proc.stdout
    return payload


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/extract-ipsw.py <UniversalMac_*.ipsw> [out_dir]")
        sys.exit(1)

    ipsw_path = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "target/esp/EFI/Silica"
    os.makedirs(out_dir, exist_ok=True)

    with zipfile.ZipFile(ipsw_path, "r") as zf:
        names = zf.namelist()
        kcache_name = next((n for n in names if n.endswith("kernelcache.release.vma2")), None)
        dt_name = next(
            (n for n in names if "DeviceTree" in n and "vma2" in n and n.endswith(".im4p")),
            None,
        )

        if not kcache_name:
            print("ERROR: kernelcache.release.vma2 not found in IPSW")
            print("Available kernelcaches:", [n for n in names if "kernelcache" in n][:10])
            sys.exit(1)

        print(f"[1/2] Extracting {kcache_name} ...")
        raw_kc = zf.read(kcache_name)
        fourcc, kc_payload = unwrap_im4p(raw_kc)
        print(f"  IM4P type={fourcc}, compressed={len(kc_payload)} bytes")
        kc_macho = decompress_if_lzfse(kc_payload)
        magic = int.from_bytes(kc_macho[:4], "little")
        if magic != 0xFEEDFACF:
            raise ValueError(f"Unpacked kernelcache is not a 64-bit Mach-O (magic={magic:#x})")
        print(f"  Unpacked Mach-O: {len(kc_macho)} bytes (magic={magic:#x})")
        kc_out = os.path.join(out_dir, "kernelcache")
        with open(kc_out, "wb") as f:
            f.write(kc_macho)
        print(f"  Wrote {kc_out}")

        if dt_name:
            print(f"[2/2] Extracting {dt_name} ...")
            raw_dt = zf.read(dt_name)
            dt_fourcc, dt_payload = unwrap_im4p(raw_dt)
            dt_bytes = decompress_if_lzfse(dt_payload)
            dt_out = os.path.join(out_dir, "devicetree.adt")
            with open(dt_out, "wb") as f:
                f.write(dt_bytes)
            print(f"  IM4P type={dt_fourcc}, unpacked ADT={len(dt_bytes)} bytes -> {dt_out}")
        else:
            print("[2/2] DeviceTree.vma2*.im4p not found; monitor will use synthetic vma2 ADT.")


if __name__ == "__main__":
    main()
