#!/usr/bin/env bash
set -euo pipefail

# Build a ready-to-flash UEFI GPT disk image for booting Arm64e macOS 15.5 on a real x86_64 PC.
# Zero sudo / zero loop mounts required (uses sfdisk + mkfs.vfat + mtools).
#
# Modes:
#   --mode usb-live (default, SAFEST for a 32GB USB stick):
#     Creates target/silica-usb-live.img (~1.7 GiB GPT + FAT32 ESP) containing
#     BOOTX64.EFI + kernelcache + devicetree.adt + trustcache + config.toml + disk.img.
#     UEFI loads disk.img into high RAM before ExitBootServices -> NEVER touches internal SSDs!
#
#   --mode nvme-disk (dedicated NVMe SSD):
#     Creates target/silica-nvme.img (~1.62 GiB GPT) preserving p1=APFS BaseSystem,
#     p2=xART, p3=scratch at their exact LBA offsets, and appending p4=128 MiB FAT32 ESP.

MODE="usb-live"
SKIP_BUILD=0
OUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --no-build) SKIP_BUILD=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,16p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

for tool in sfdisk mkfs.vfat mmd mcopy; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required tool '$tool' not found in PATH" >&2
    exit 1
  fi
done

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "[mk-usb] Building latest BOOTX64.EFI..."
  bash scripts/build-uefi.sh
fi

ESP_SRC="target/esp"
if [[ -f "$ESP_SRC/EFI/Silica/kernelcache" ]]; then
  ESP_APP="$ESP_SRC/EFI/Silica"
else
  ESP_APP="$ESP_SRC/EFI/HackedSilicon"
fi
NVME_IMG="target/nvme-disk.img"
for f in \
  "$ESP_SRC/EFI/BOOT/BOOTX64.EFI" \
  "$ESP_APP/kernelcache" \
  "$ESP_APP/devicetree.adt" \
  "$ESP_APP/trustcache" \
  "$ESP_APP/config.toml" \
  "$NVME_IMG"
do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: missing required file: $f" >&2
    exit 1
  fi
done

populate_esp_fat() {
  local fat_img="$1"
  local include_disk="$2"
  mmd -i "$fat_img" ::/EFI ::/EFI/BOOT ::/EFI/Silica
  mcopy -i "$fat_img" "$ESP_SRC/EFI/BOOT/BOOTX64.EFI" ::/EFI/BOOT/BOOTX64.EFI
  mcopy -i "$fat_img" "$ESP_APP/kernelcache" ::/EFI/Silica/kernelcache
  mcopy -i "$fat_img" "$ESP_APP/devicetree.adt" ::/EFI/Silica/devicetree.adt
  mcopy -i "$fat_img" "$ESP_APP/trustcache" ::/EFI/Silica/trustcache
  mcopy -i "$fat_img" "$ESP_APP/config.toml" ::/EFI/Silica/config.toml
  if [[ -f "$ESP_APP/fw/lnl_guc.bin" ]]; then
    mmd -i "$fat_img" ::/EFI/Silica/fw
    mcopy -i "$fat_img" "$ESP_APP/fw/lnl_guc.bin" ::/EFI/Silica/fw/lnl_guc.bin
  fi
  if [[ "$include_disk" == "1" ]]; then
    echo "[mk-usb] Copying 1.46 GiB APFS BaseSystem -> \\EFI\\Silica\\disk.img ..."
    mcopy -i "$fat_img" "$NVME_IMG" ::/EFI/Silica/disk.img
  fi
}

if [[ "$MODE" == "usb-live" ]]; then
  OUT="${OUT:-target/silica-usb-live.img}"
  TMP_FAT="${OUT}.esp.tmp"
  rm -f "$OUT" "$TMP_FAT"

  # 1 MiB GPT header + 1680 MiB FAT32 ESP + 1 MiB backup GPT = 1682 MiB (fits easily on any >=2GB / 32GB USB)
  ESP_START_SECT=2048
  ESP_SIZE_MIB=1680
  ESP_SECTS=$(( ESP_SIZE_MIB * 2048 ))
  TOTAL_SECTS=$(( ESP_START_SECT + ESP_SECTS + 2048 ))

  echo "[mk-usb] Creating ${ESP_SIZE_MIB} MiB FAT32 EFI System Partition..."
  truncate -s "$(( ESP_SECTS * 512 ))" "$TMP_FAT"
  mkfs.vfat -F 32 -n "SILICA" "$TMP_FAT" >/dev/null
  populate_esp_fat "$TMP_FAT" 1

  echo "[mk-usb] Assembling GPT USB Live image -> $OUT ..."
  truncate -s "$(( TOTAL_SECTS * 512 ))" "$OUT"
  sfdisk "$OUT" >/dev/null <<EOF
label: gpt
unit: sectors

start=${ESP_START_SECT}, size=${ESP_SECTS}, type=C12A7328-F81F-11D2-BA4B-00A0C93EC93B, name="EFI System"
EOF
  dd if="$TMP_FAT" of="$OUT" bs=512 seek="$ESP_START_SECT" conv=notrunc status=none
  rm -f "$TMP_FAT"

  echo ""
  echo "=== USB Live Image Ready (Zero Internal SSD Risk!) ==="
  ls -lh "$OUT"
  echo ""
  echo "Flash to your 32GB USB drive (replace /dev/sdX with your actual USB device from lsblk):"
  echo "  sudo dd if=$OUT of=/dev/sdX bs=4M status=progress conv=fsync && sync"
  echo ""
  echo "Real x86_64 PC BIOS settings:"
  echo "  - Boot Mode: UEFI (64-bit)"
  echo "  - Secure Boot: Disabled"
  echo "  - RAM: >= 8 GiB (16 GiB recommended; 2 GiB guest RAM + 1.5 GiB Live disk in RAM)"
  echo "  - CPU: x86-64-v3 (Intel 4th gen Haswell+ / AMD Ryzen+)"
  echo "  - Note: Internal NVMe SSDs are NOT touched in USB Live mode."

elif [[ "$MODE" == "nvme-disk" ]]; then
  OUT="${OUT:-target/silica-nvme.img}"
  TMP_FAT="${OUT}.esp.tmp"
  rm -f "$OUT" "$TMP_FAT"

  # Clone existing GPT NVMe image (p1=APFS BaseSystem, p2=xART, p3=4M) and append p4=128 MiB FAT32 ESP
  cp "$NVME_IMG" "$OUT"
  ORIG_BYTES=$(stat -c%s "$OUT")
  ORIG_SECTS=$(( ORIG_BYTES / 512 ))
  # Align p4 start to 2048-sector (1 MiB) boundary beyond existing partitions
  P4_START=$(( ((ORIG_SECTS + 2047) / 2048) * 2048 ))
  P4_SIZE_MIB=128
  P4_SECTS=$(( P4_SIZE_MIB * 2048 ))
  TOTAL_SECTS=$(( P4_START + P4_SECTS + 2048 ))

  echo "[mk-usb] Extending NVMe GPT image and appending ${P4_SIZE_MIB} MiB FAT32 ESP (p4)..."
  truncate -s "$(( TOTAL_SECTS * 512 ))" "$OUT"
  # Move backup GPT to end of extended image and append p4 without disturbing p1..p3
  sfdisk --no-reread "$OUT" --append >/dev/null <<EOF
start=${P4_START}, size=${P4_SECTS}, type=C12A7328-F81F-11D2-BA4B-00A0C93EC93B, name="EFI System"
EOF

  truncate -s "$(( P4_SECTS * 512 ))" "$TMP_FAT"
  mkfs.vfat -F 32 -n "SILICA" "$TMP_FAT" >/dev/null
  populate_esp_fat "$TMP_FAT" 0
  dd if="$TMP_FAT" of="$OUT" bs=512 seek="$P4_START" conv=notrunc status=none
  rm -f "$TMP_FAT"

  echo ""
  echo "=== Standalone NVMe SSD Image Ready ==="
  ls -lh "$OUT"
  echo "Flash ONLY to a dedicated spare NVMe SSD (e.g. /dev/nvme1n1):"
  echo "  sudo dd if=$OUT of=/dev/nvmeXn1 bs=4M status=progress conv=fsync && sync"
else
  echo "ERROR: unknown --mode '$MODE' (use 'usb-live' or 'nvme-disk')" >&2
  exit 1
fi
